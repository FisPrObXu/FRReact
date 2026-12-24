// Convert a trusted local GEMS3K key-value system to a full JSON table.
#include <GEMS3K/node.h>
#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    TNode node;
    if (node.GEM_init(argv[1]) != 0) {
        std::cerr << node.ipmLogError() << '\n';
        return 1;
    }
    GEMS3KGenerator::default_type_f = GEMS3KGenerator::f_json;
    const std::filesystem::path dst(argv[2]);
    if (!std::filesystem::create_directory(dst)) return 2;
    auto save = [&](const char* name, const std::string& bytes) {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(dst / name);
        out << bytes;
        out.close();
    };
    save("dch.json", node.datach_to_string(false, false));
    save("ipm.json", node.gemipm_to_string(false, false, false));
    save("dbr.json", node.databr_to_string(false, false));
    save("system.lst", "-j dch.json ipm.json dbr.json\n");
}
