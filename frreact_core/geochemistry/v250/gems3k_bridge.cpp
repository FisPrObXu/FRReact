// Minimal C ABI for one TNode per worker. No MPI, filesystem paths or Python objects.
#include <GEMS3K/node.h>
#include <GEMS3K/gems3k_version.h>
#include <memory>
#include <algorithm>
#include <string>

namespace {
thread_local std::string error;
struct Session {
    TNode node;
    std::string buffer;
};
template<class Func> int guarded(Func action) noexcept {
    try {
        error.clear();
        action();
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unexpected GEMS3K error";
    }
    return -1;
}
void check(long status, TNode& node, const char* step) {
    if (status != 0)
        throw std::runtime_error(std::string(step) + " (" + std::to_string(status)
                                 + ") " + node.ipmLogError());
}
}

extern "C" {
const char* fr_gem_error() noexcept { return error.c_str(); }
const char* fr_gem_version() noexcept { return GEMS3K_VERSION; }

int fr_gem_open(const char* dch, const char* ipm, const char* dbr, Session** out) noexcept {
    *out = nullptr;
    return guarded([&] {
        auto ptr = std::make_unique<Session>();
        check(ptr->node.GEM_init(std::string(dch), std::string(ipm), std::string(dbr)),
              ptr->node, "GEM_init");
        *out = ptr.release();
    });
}
void fr_gem_close(Session* ptr) noexcept { delete ptr; }

int fr_gem_axis(Session* s, int axis, long i, const char** name) noexcept {
    return guarded([&] {
        auto* d = s->node.pCSD();
        if (axis == 0) *name = d->ICNL.at(d->xic[i]).c_str();
        else if (axis == 1) *name = d->DCNL.at(d->xdc[i]).c_str();
        else if (axis == 2) *name = d->PHNL.at(d->xph[i]).c_str();
        else throw std::invalid_argument("unknown GEMS3K axis");
    });
}

void fr_gem_info(Session* s, long* sizes, double* controls) noexcept {
    const auto* d = s->node.pCSD();
    sizes[0] = d->nICb;
    sizes[1] = d->nDCb;
    sizes[2] = d->nPHb;
    controls[0] = s->node.solverSettings()->DHB;
    controls[1] = s->node.solverSettings()->DK;
}

int fr_gem_load(Session* s, const char* json) noexcept {
    return guarded([&] {
        check(s->node.GEM_read_dbr(std::string(json), true), s->node, "GEM_read_dbr");
    });
}
int fr_gem_dump(Session* s, const char** json) noexcept {
    return guarded([&] {
        check(s->node.GEM_write_dbr(s->buffer), s->node, "GEM_write_dbr");
        *json = s->buffer.c_str();
    });
}

// The simdjson writer in 5.4.1 defaults to 15 significant digits. Retain
// the native chemical DBR doubles, including bounds and restart guesses.
int fr_gem_values(Session* s, double* dest, size_t count) noexcept {
    return guarded([&] {
        auto* d = s->node.pCNode();
        const auto* c = s->node.pCSD();
        auto copy = [&](const double* data, size_t size) {
            if (!size) return;
            if (!data || !dest || size > count) throw std::invalid_argument("Invalid DBR vector");
            dest = std::copy_n(data, size, dest);
            count -= size;
        };
        const double scalars[] = {d->TK,d->P,d->Vs,d->Vi,d->Ms,d->Mi,d->Gs,d->Hs,d->Hi,
                                  d->IC,d->pH,d->pe,d->Eh,d->Tm,d->dt};
        copy(scalars, 15);
        for (auto* p : {d->bIC,d->rMB,d->uIC,d->bSP}) copy(p,c->nICb);
        for (auto* p : {d->xDC,d->gam,d->dll,d->dul}) copy(p,c->nDCb);
        for (auto* p : {d->xPH,d->omPH}) copy(p,c->nPHb);
        if (c->nAalp) copy(d->aPH,c->nPHb);
        for (auto* p : {d->vPS,d->mPS,d->xPA,d->amru,d->amrl}) copy(p,c->nPSb);
        copy(d->bPS,c->nICb*c->nPSb);
        if (count) throw std::invalid_argument("Trailing DBR values");
    });
}

// Separate entry point. Loading, inspecting and serializing a DBR never runs IPM.
int fr_gem_solve(Session* s, int warm, long* status) noexcept {
    return guarded([&] {
        auto* d = s->node.pCNode();
        d->NodeStatusCH = warm ? NEED_GEM_SIA : NEED_GEM_AIA;
        *status = s->node.GEM_run(warm != 0);
        if (*status != OK_GEM_AIA && *status != OK_GEM_SIA)
            check(*status ? *status : -1, s->node, "GEM_run");
    });
}
}
