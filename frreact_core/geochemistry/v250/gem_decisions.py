"""Shared native-input contract for GEMS3K modeling decisions.

The desktop decision panel, model builder and native GEMS3K input builders all
resolve the same supported activity/generation capability here.  Unsupported
options are rejected explicitly instead of silently falling back to the
Helgeson/NaCl package used by the current CT models.

The actual native equations/parameter validation live in
``geochemistry.v250.gem_models``; this module binds those contracts to the
legacy decision vocabulary (background/mode) without relabelling models.
"""
from . import gem_models
from .gem_system import require

AQUEOUS = dict(
    code="H",
    name="THelgeson",
    family="Extended Debye-Huckel",
    native_key="AQELIA/aq_gen/EDH_H",
    native_name="EDH_H",
    sMod="HNNSNNNN",
    LsMod=(2, 0, 4),
    background="NaCl",
    mode="SIA",
    guidance_max_I=1.5,
    params=[0.03, 3.72, 1.0, 1.0, 1.0],
)

SUPPORTED_CODES = ("H", "D", "1")
SUPPORTED_BACKGROUNDS = ("NaCl", "constant", "KCl", "NaOH", "KOH", "none")
SUPPORTED_MODES = ("SIA",)

_H_BACKGROUNDS = {0: "constant", 1: "NaCl", 2: "KCl",
                  3: "NaOH", 4: "KOH"}


def _display_name(code):
    return AQUEOUS["name"] if code == "H" else gem_models.AQUEOUS[code]["name"]


def _default_background(code, params):
    if code == "H":
        return _H_BACKGROUNDS[int(params[4])]
    return "none"


def activity_contract(background=None, mode=None, *, code=None, params=None,
                      requested=None):
    """Return requested/effective activity policy or raise an explicit refusal."""
    if isinstance(requested, dict):
        code = requested.get("code", code)
        params = requested.get("params", requested.get("parameters", params))
        background = requested.get("background", background)
        mode = requested.get("mode", mode)
    code = AQUEOUS["code"] if code is None else code
    if code not in SUPPORTED_CODES:
        raise ValueError(
            f"GEMS3K 原生生成器仅支持已核验的水溶液模型 {SUPPORTED_CODES}；"
            f"请求 {code!r} 缺少对应参数与生成能力；不能静默回退到 H/NaCl")
    info = gem_models.AQUEOUS[code]
    if params is None:
        params = list(info["default_params"])
    vals, param_warnings = gem_models.validate_aqueous_params(code, params)
    if mode is None:
        mode = AQUEOUS["mode"]
    expected_background = _default_background(code, vals)
    requested_background = expected_background if background is None else background
    supported_backgrounds = (tuple(_H_BACKGROUNDS.values()) if code == "H"
                             else ("none",))
    if requested_background not in supported_backgrounds or mode not in SUPPORTED_MODES:
        raise ValueError(
            "GEMS3K 原生生成器仅支持已核验水溶液模型 "
            f"{SUPPORTED_CODES} 与对应背景/模式；请求 "
            f"code={code!r}, background={requested_background!r}, mode={mode!r} "
            f"（该模型参数对应的背景为 {expected_background!r}）"
            "缺少对应参数与生成能力；不能静默回退到 NaCl/H")
    if requested_background != expected_background:
        raise ValueError(
            f"模型 {code} 参数背景为 {expected_background!r}，与请求 "
            f"background={requested_background!r} 不一致；缺少对应参数与生成能力，"
            "拒绝改写或静默回退参数")
    effective = dict(
        code=code, name=_display_name(code), family=info["family"],
        native_key=info["native_key"], native_name=info["generator_key"],
        sMod=info["sMod"], LsMod=list(info["LsMod"]),
        background=requested_background, mode=mode,
        params=vals, parameter_warnings=list(param_warnings),
        validity=dict(info.get("validity", {})),
        warning=info.get("warning"),
    )
    return dict(
        requested=dict(code=code, name=_display_name(code),
                       background=requested_background, mode=mode,
                       params=vals),
        effective=effective,
        supported=True, conflict=False,
    )


def verify_model_activity(model):
    """Validate the model decision block before compiling native systems."""
    require(isinstance(model, dict), "模型决策须为对象")
    code = (model.get("activity_code") or model.get("aqueous_code")
            or model.get("aqueous_model") or AQUEOUS["code"])
    if isinstance(code, dict):
        params = code.get("params", code.get("parameters"))
        code = code.get("code", AQUEOUS["code"])
    else:
        params = model.get("activity_params",
                           model.get("activity_parameters",
                                     model.get("aqueous_params")))
    background = model.get("background")
    mode = model.get("mode")
    return activity_contract(background, mode, code=code, params=params)


def native_ipm_activity(ipm, *, phase_index=0):
    """Read the actual IPM sMod/PMc back into the shared decision vocabulary.

    ``ipm`` may contain additional gas/fluid phases.  ``phase_index`` selects
    the aqueous solution phase (default 0, matching native generation order).
    """
    from .gem_system import require as _require
    sMod = list(ipm.get("sMod") or [])
    LsMod = list(ipm.get("LsMod") or [])
    PMc = list(ipm.get("PMc") or [])
    _require(0 <= phase_index < len(sMod),
             f"原生 IPM 缺少相 {phase_index} 的 sMod 记录")
    raw = sMod[phase_index]
    if not isinstance(raw, str) or not raw or raw[0] not in gem_models.AQUEOUS:
        raise ValueError(f"原生 IPM 水相模型 {raw!r} 不是已核验的模型 {SUPPORTED_CODES}")
    code = raw[0]
    info = gem_models.AQUEOUS[code]
    _require(raw == info["sMod"],
             f"原生 IPM 水相模型 {raw!r} 不等于 {code} 的 sMod {info['sMod']}")
    lm = LsMod[phase_index * 3:phase_index * 3 + 3]
    _require(lm == list(info["LsMod"]),
             f"原生 IPM LsMod {lm} 不符合 {code} 模型 {info['LsMod']}")
    offset = sum(LsMod[q * 3] * LsMod[q * 3 + 2] for q in range(phase_index))
    plen = lm[0] * lm[2]
    _require(len(PMc) >= offset + plen,
             "原生 IPM 缺少 PMc 活度参数段")
    pmc_full = PMc[offset:offset + plen]
    vals, param_warnings = gem_models.validate_aqueous_params(code, pmc_full[:5])
    flag_mol = int(pmc_full[5]) if len(pmc_full) > 5 else 0
    background = _default_background(code, vals)
    return dict(
        code=code, name=_display_name(code), family=info["family"],
        native_key=info["native_key"], native_name=info["generator_key"],
        sMod=[raw], LsMod=lm, PMc=pmc_full, raw_sMod=raw,
        flagMol=flag_mol, background=background,
        parameters=dict(PMc=pmc_full, params=vals),
        phase_index=phase_index, phase_count=len(sMod),
        all_sMod=sMod, warnings=list(param_warnings),
    )


def native_ipm_gas(ipm):
    """Read optional gas/fluid phase model metadata from IPM.

    Returns ``None`` when the IPM contains no generated gas/fluid phase.
    """
    sMod = list(ipm.get("sMod") or [])
    LsMod = list(ipm.get("LsMod") or [])
    LsMdc = list(ipm.get("LsMdc") or [])
    DMc = list(ipm.get("DMc") or [])
    found = []
    for idx, raw in enumerate(sMod):
        if not isinstance(raw, str) or not raw or raw[0] not in gem_models.GAS \
                or raw[0] == "-":
            continue
        code = raw[0]
        info = gem_models.GAS[code]
        require(raw == info["sMod"],
                f"原生气相模型 {raw!r} 不等于 {code} 的 sMod {info['sMod']}")
        lm = LsMod[idx * 3:idx * 3 + 3]
        require(lm == list(info["LsMod"]),
                f"原生气相 LsMod {lm} 不符合 {code} 模型 {info['LsMod']}")
        lmd = LsMdc[idx * 3:idx * 3 + 3] if len(LsMdc) >= idx * 3 + 3 else []
        col = LsMdc[idx * 3] if len(LsMdc) > idx * 3 else 0
        found.append(dict(
            code=code, name=info["name"], family=info["family"],
            native_key=info["native_key"], sMod=[raw], raw_sMod=raw,
            LsMod=lm, LsMdc=lmd, dmc_columns=col, DMc=DMc,
            phase_index=idx, phase_count=len(sMod),
        ))
    if not found:
        return None
    require(len(found) == 1, f"IPM 含多个气相/流体相，当前单气相路径不支持: {found}")
    return found[0]
