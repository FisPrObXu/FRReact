"""Snapshot the E-G1 entry points and verify their live scientific helpers."""
from hashlib import sha256
import json
from pathlib import Path

from project_results.store import sha256_file
from project_results.workflow import local_file


DRIVER = 'coupled_g1_window.py'
AUDITOR = 'audit_coupled_g1_window.py'
_ENTRYPOINTS = (DRIVER, AUDITOR)
FEED_FILES = {'B': 'B_IGT_300_closed_reference.raw', 'MIX1': 'candidate_MIX1.raw',
              'A0': 'A_ref_280.raw', 'A': 'A_ref_255.raw', 'MIX2': 'candidate_MIX2.raw'}
FEED_EVENTS = {'B_supply': 'B', 'MIX1_supply': 'MIX1', 'A_supply': 'A', 'MIX2_supply': 'MIX2'}
CONTINUATION_EVENTS = (*FEED_EVENTS, 'sealed_hold')


def entrypoint_dir(root):
    return root/'geochemistry/v250/native_g1'


def event_kind(stage):
    return next((event for event in CONTINUATION_EVENTS
                 if stage == event or stage.startswith(event + '_')), None)

_CASE_HELPERS = ('continuous_0d.py', 'fluid_screen.py', 'liquid_properties.py', 'phase_gas_screen.py')
_CORE_HELPERS = (
    'rc3/fluids.py', 'rc3/phases.py', 'rc3/raw_totals.py', 'rc3/transport.py',
    'v200/aqueous_preparation.py',
    'v250/directed_faces.py', 'v250/g1_gas_properties.py', 'v250/g1_native_equilibrium.py',
    'v250/g1_pressure_storage.py', 'v250/g1_source_receipt.py', 'v250/g1_transport.py',
    'v250/history.py', 'v250/implicit_transport.py', 'v250/mineral_basis.py',
    'v250/native_flow_axes.py', 'v250/phase_database.py', 'v250/reaction_partitions.py',
    'v250/storage_redistribution.py', 'v250/supply_time.py',
)


# R4 adds an opt-in stock basis and a native phase modifier. Default
# calls preserve the old equations. Match both the archived and live
# bytes for those specific compatible transitions.
_R4_BACKCOMPAT = {
    'case_helpers/fluid_screen.py': ('59b2ffe202746394c4e9eb2a8ab0e3f138c33262d39aa8c328ae95a73095a4c8', ('160da34d5947ca4a8b8788eb99a438cdbef523fb07081554eeee9efa39b433b2',)),
    'geochemistry/v250/g1_transport.py': (
        '91b811a97d2cb89631665db52e13aadd8b3b28db4ff30fe2b05764592f3c06b4',
        ('02a4c6603b343943db2217bfba4094412408c49aa6e9f5cee517cfd6680bacf4',
         'ec66b432e92090fd98c85d6849723581fb4efd62d46c537f65ac5ac1fbb13085',
         '202d7261fe5416ab4bd894893b06377f94c89073901e5ab36b0fe0a3a2b384e5',
         '178e6220d713b20b06ae4d645eefc2607c98ce9b43db89ee951df6989197596f')),
    # Archived entrypoints omit the ordering argument and retain COLAMD.
    'geochemistry/v250/implicit_transport.py': (
        '9f4c1166ddb68d2c51b99702f55c93f4d331abe0492693819d32dc184cb616bf',
        ('5e2afaaac14e0d159d7c0ca060aa7c8b8dca904092815b43528d4b85d7b7a44b',
         'cf347a5e2f39366a5cc895367e7055681ef378d7b479d34d8a7d49018a9999ec')),
    'case_helpers/continuous_0d.py': (
        '87b479a07e03fef7e4554ec2f7e8f8a8a48163c8b39adec80a024abcee4b9bc9',
        ('6e25e942025a9168ab14d92d6cdb6f7ff788d5eea07687455c7b1e9cc2835941',)),
    'case_helpers/liquid_properties.py': (
        '76cc196df155f0b9f9e17473ec373389933cb0325f3f1cf1a6f8931e661becaf',
        ('a349acc27fd7ce599e6f126af9b68315a77fd42fa207808db6d7c9763672d784',)),
    'geochemistry/v250/g1_pressure_storage.py': (
        '7485414c8685773c9bfff728a0b1c029716d613776822e500a19ef1f69a35a8b',
        ('a307a14315d4f00f00d16c38bfba8abded530887e836636dff15b11798c4feea',)),
    # The one-pass RAW reader preserves the accepted text and numeric state.
    'geochemistry/v200/aqueous_preparation.py': (
        'ee3177cf90e1a7006791e83fc1805321bf7ed97a6951507184d4d6f6d699c947',
        ('a911c07637826d856ad06141c4e4a6620391a662ccec558c1259b9d1f80e6e16',)),
    'geochemistry/v250/g1_native_equilibrium.py': (
        'feb13da6308c41db0f2497e6f825045dc57230d25689fd464e2007cd91d460d1',
        ('d6453c50f12c3fae7ca6c4b6f07f0f728749d981e8abf3a528094c5a81f20146',
         'de4486bfb70e13d8acb15eebb556596f4d7818f226a86227c4a2408a9cb008fd',
         '99ed1ef5c21abb1bf0be42635a2a7502bff87e86a4383110ae9f6d012b2ee741',
         'edd9e13d6c707ca9682046275ace39dc8ae0f9c2cb22a4438839838e4043a11e',
         '236160287b47fe242c26819952b67a88d95272ac41834201aad8a95ff68e50f8')),
    'geochemistry/v250/g1_native_batch.py': (
        'ab4b1f2607ea764be85e721d497c7b7a5d8a2c9b4cb39ac4cf7442f8e4d37c8f',
        ('0f204de543992ddec4df1561d57a79b05bc4486dcc588129a2f539cbb6ba3730',)),
    # G1 calls only inlet_boundary_schedule and allocation from these two
    # modules. The generic class solver and its shard layout have separate entry points.
    'geochemistry/v250/history.py': (
        'ac02cbc1bfaae96fd6cce1cf15a496b66233c4b58236e9fa6e239a704e27474a',
        ('ed73ee6d17065b3077bbee0faa46eefffa27b2e39e68447ddb5da7f46f400754',
         '98281229562367cb3afa65a3c214cf7221ebbdad808eb19f81e34ac08cc9c9a1')),
    'geochemistry/v250/reaction_partitions.py': (
        'd7095ef40958f56842e74b522aba14bc76f97e01f9ebf74ae68c360121ec514c',
        ('03d2514791896336bb23023f481912f6b7c7ab63bfbf17b25b934464d15d906d',)),
    # Archived G1 drivers use the default direct remap. New ordered trials
    # explicitly pass the reduced pressure that generated the flux.
    'geochemistry/v250/storage_redistribution.py': (
        'bb2f3e84715a48dd324a830b3bb05246cbca612b7972bd9d6832f77a8240b908',
        ('e1d74e32a0db4bc037db3525c8e060fbbfb3ead7a72f0672bd02d7d8b68fef83',)),
    'geochemistry/v250/mineral_basis.py': (
        'e0933a8cf9d3d880013d40533437ad9d0c2c46236a34c6a1f625193a3ed8a7ea',
        ('d361e02b1afe1b1412ec21463bfff30437d44d17de1686308eaee3c973a52852',
         'a9c353ed83900f7b1a447a8db17c2c9dae4dafc00668fe84e23f93f973a7bdb3',
         'd82fdbaff01800e2b29243ed52e674b48ab2750c6f6d24077eac14a9b4027055')),
    'geochemistry/v250/phase_database.py': (
        '748c09eadbbb20687a560222a0162f8c2838a489ed53b8f4ba601621ccdb1494',
        ('f61f2506828ff0293bd6a13a7411669f4c6b965cb4ecf565682123ce4a805bb4', '5a592a5b5707d98458366bc993fb1d7a6f304e8df2b5ee562fe7278e8387fc30')),
}
_COMPATIBLE_VERIFIERS = (
    '01c37aa2e78adf4854446af33285254af6734254399b24b3a8c51cace1643cad',
    '231cca4c4d27611b79a431daabd100bb7cce20890631a4a6e496770a647cf6ce',
    'db68eaf07c060a4abb0d24341889fdbfe5cc548eb2918b3c1e76462e5e35cabb',
    '0a9cc46fbd2aca2594b7f1d0ffcf33d466c5493a78fe4e2a784d5ab53656794b',
    '34e216f71523d42660495c603cb2d3dbadecc07d5a684b22faba0191664ab45c',
    '405a96b1e30f4da2eafb4526c89f7f093e5b951d5c2e2a6716b601479b2003e6',
    '007d5173d0efa3e85923ca0ed3ea1d1c45717d836eac938cf71a14612a574a24',
    '0b52c95cb9471624fee71de3089b8acf22d07279f88ad2df316eb61ed1454f27',
    '94f971be733e3c6d21b523f1298618b45f53ec34e030abddad04686195861163',
    'c84d73e8cd80727085be5bc86d1107b24e6dfa228c3e572117e84b5c7838b92c',
    'f61008c4c2d743b899836eb4bc4f33d621cad840707d8e1105af18cbd4fd604f',
    '67988af812bd0d1f78c8bd5bc001faa8db81e4b5fb30307c8be476f28413ae95',
    '0570beb7f83a0e0eaa3d7d1d85bf85f473fa145a7461299bfc66785d9a38659c',
    '4be856710353730a8fc978c7b0eaf6fa224c3fe5c74e46a6570cdfc8d2db1487',
    '756d2a3d8f0de1a36f1cace9929d8eafd5b637cc529052a9d1044d547349a4dd',
    'd741d13bfa1eb1a997e06851857f77629cc4747179e5becb085a7d5a114819e7',
    '489f9286babb36fee4b9b82a1aa90cd24b5d807f8c2303ab3e45787a06e39136',
    '73463ab534850337180b005cd4ba7ac8cdec28904f2bdd005d68ed3a49b87079',
    '1afbefb2a2d8cdca1ba7129fb18f9d6219c43d49b9867058e4633aefb8e9715d',
    '8e32727514f969b46ca9292cdb9ecc0b161e1cc26b950c658effc6507aa95a70',
    'c1fe1225ef6dd2051fd791a784a69afcf5bf894e7495f16dc34e6e12a0db88f8',
)

def compatible_helper(member, archived, live):
    if archived==live:
        return True
    if member=='geochemistry/v250/g1_source_receipt.py':
        return archived in _COMPATIBLE_VERIFIERS
    if member=='geochemistry/v250/history.py' and live in (
            '8d841ffa1364786f3194769b510b4a3e105d7b3f7e4dde139ee30c8a3aecf589',
            '2a3c48fedd33cbb828476129c7de6f92fbdc008929a2214c1544011005be9ad1'):
        previous, older=_R4_BACKCOMPAT[member]
        return archived in (previous,*older,'8d841ffa1364786f3194769b510b4a3e105d7b3f7e4dde139ee30c8a3aecf589')
    update=_R4_BACKCOMPAT.get(member)
    return update is not None and live==update[0] and archived in update[1]


def _helpers(root, case):
    return ({f'case_helpers/{name}': entrypoint_dir(root)/name for name in _CASE_HELPERS}
            | {f'geochemistry/{name}': root/'geochemistry'/name for name in _CORE_HELPERS})


def freeze(run, entrypoints, root, case, *, charge_policy=False, framework_checkpoint=False, batch_anchors=False):
    """Capture the actual driver and auditor, including a replay's archived copies."""
    snapshot=run/'source_snapshot'
    snapshot.mkdir(exist_ok=False)
    sources={name: entrypoints/name for name in _ENTRYPOINTS} | _helpers(root, case)
    if charge_policy:
        sources["geochemistry/v250/charge_policy.py"]=root/"geochemistry/v250/charge_policy.py"
    if framework_checkpoint:
        sources["geochemistry/v250/g1_checkpoint.py"]=root/"geochemistry/v250/g1_checkpoint.py"
    if batch_anchors:
        sources['geochemistry/v250/g1_native_batch.py']=root/'geochemistry/v250/g1_native_batch.py'
    fingerprints={}
    for member, path in sources.items():
        content=path.read_bytes()
        frozen=snapshot/member
        frozen.parent.mkdir(parents=True,exist_ok=True)
        with frozen.open('xb') as handle:
            handle.write(content)
        fingerprints[member]=sha256(content).hexdigest()
    return fingerprints


def verify(run, fingerprints, root, case):
    """Validate archived bytes and the live helpers still imported by replay."""
    helpers=_helpers(root, case)
    if isinstance(fingerprints,dict) and "geochemistry/v250/supply_time.py" not in fingerprints:
        helpers.pop("geochemistry/v250/supply_time.py")
    if isinstance(fingerprints,dict) and "geochemistry/v250/charge_policy.py" in fingerprints:
        helpers["geochemistry/v250/charge_policy.py"]=root/"geochemistry/v250/charge_policy.py"
    if isinstance(fingerprints,dict) and "geochemistry/v250/g1_checkpoint.py" in fingerprints:
        helpers["geochemistry/v250/g1_checkpoint.py"]=root/"geochemistry/v250/g1_checkpoint.py"
    if isinstance(fingerprints,dict) and 'geochemistry/v250/g1_native_batch.py' in fingerprints:
        helpers['geochemistry/v250/g1_native_batch.py']=root/'geochemistry/v250/g1_native_batch.py'
    if not isinstance(fingerprints, dict) or set(fingerprints)!=set(_ENTRYPOINTS)|set(helpers):
        raise ValueError('G1 冻结源码清单缺失或不完整')
    snapshot=run/'source_snapshot'
    if snapshot.is_symlink():
        raise ValueError('G1 冻结源码目录须随本次运行归档')
    entries={}
    for member, expected in fingerprints.items():
        archived=local_file(snapshot,member)
        if sha256_file(archived)!=expected:
            raise ValueError(f'G1 归档源码指纹变化：{member}')
        if member in helpers:
            worktree=helpers[member]
            if not worktree.is_file() or not compatible_helper(member,expected,sha256_file(worktree)):
                raise ValueError(f'G1 当前依赖与运行冻结版本不同：{member}')
        else:
            entries[member]=archived
    return entries

# Native checkpoints written before explicit format tags. Match BOTH frozen entry
# points. Several driver revisions intentionally shared an unchanged auditor.
NATIVE_FORMAT = 'frreact.g1-native/2'
AUDIT_FORMAT = 'frreact.g1-audit/2'
AUDITOR_VERSION = 'frreact.g1-auditor/2'
Z2_251_AUDITOR = '1be2be784f00833f332ee279a2805179db9dc9713de27ac6711c80dfcffec004'
EARLY_REPLAY_AUDITOR = 'e510833fa5fe1122a1b94f6549cb94d5b826364d3f50897ed1d0af7ad7d380c1'
EARLY_EVENT_AUDITOR = '6d83b4274de9f8b521b58dcda2b48ef7cb2a27a5342aa04cab0102ddf7cb08fe'
UNTAGGED_AUDITORS = (EARLY_REPLAY_AUDITOR, EARLY_EVENT_AUDITOR)
HISTORICAL_DRIVERS = {
    '1be2be784f00833f332ee279a2805179db9dc9713de27ac6711c80dfcffec004': {
        '78830ac40663d0e74f633a68a86237a8cbcd41a9e74376800dfe0cf059fb903c',
        'c1ff9cbe3920ec2ba7dfa88337a63c365340c4dbfd6fef2fbdd8b085f4c31d51',
    },
    '5e353b91b90c9a36ec2671b7f8bbb164392d2f6df299680ea9b7be17968a184e': {
        '15d82ac0604c4007387f991edb930a8b50c874055e747980edb8909bd631e450',
        '3cd4569ff0b5c01f0d88a6857487d8a31bb9c6dbdc118082bddde7592cb681ae',
        '405a3f84a28fed03e8b9146b6e6459e80f3e77b8033c556e5c6e41eb395d429b',
        '6e3fe9c6d1fb63c7c034c8a9efdf4138d47048611e125d2eedd808d86e62d057',
        '7bfe4110774bd929f3847cce2e9e3fe06674de091415ceb13785b49e87a3daeb',
        'e13b135fd0a8e3693536ad5d1a2d76c7698c331017d15cd205a9c17e9335b663',
        'fb6d8fc4bf13196f51b7718424a344c43985ebf115e7db9da67bc88e76a7cad3',
    },
    '6d83b4274de9f8b521b58dcda2b48ef7cb2a27a5342aa04cab0102ddf7cb08fe': {
        '66b1718cac6eb5ccfe2f657c8a34564a76ddfd08cc49804bef2c374b7b5aecb6',
    },
    '8a3cd6c1581f5842649476aa470994ad45ce869f45dcec278e8442c96e87177a': {
        'a2224beb51c42a93a156881ad4721522fee10c03fb0a445914af28ccad3eace7',
        'ffa7a3b38fb93133834e985324333cdcdba5efdfd7f8fe4b9637e69e0be8adea',
    },
    'a3264826dbfb89b8cfc2bc3488463ef9fc32f92348d58dd70b1923a72e95b979': {
        'fba0c364e65673ed38b9f05caa2c99e4a6cc2fa68e262affd9627c2d9faa733d',
    },
    'bc31d1e5f0450dc5bb24c84fdd263ca9f03399ff732a3cd9618041d14c340ab2': {
        '30347ecc2c9aead34e01848c59dd792a15bddcea6e6b1ab8264f81e6d5143fd6',
        'ef15b7919a0a867c7bdeaafc885ee43fac275168495f6bcb7daebd86028667a2',
    },
    'bd9b62039274d93745ebf5fa24ed88f49eb1932f8553b5385e80ac5d39034d11': {
        'ef15b7919a0a867c7bdeaafc885ee43fac275168495f6bcb7daebd86028667a2',
    },
    'd8385aa40d5123dda51f92ab30adeb3955343519b0dd3e803a9e8dc4a34df827': {
        '812668907fc57f9d7f84b3a85a830d44429de037a35235aca8983ab11c8b35c5',
        '9651e73a2cc528029e0e8c935eb9c3f8447934f4016d7854f1ffcff7289661f3',
        'ffa7a3b38fb93133834e985324333cdcdba5efdfd7f8fe4b9637e69e0be8adea',
    },
    'e510833fa5fe1122a1b94f6549cb94d5b826364d3f50897ed1d0af7ad7d380c1': {
        'ffae1ed6a5ea75b93c8d449ea845b99269f06c06f54cb43344093f498a7dc549',
    },
    'f1f4faad5c14400f556f99d38d9cf08295996c307bf28404a113be9a1b9d2502': {
        '09ed81c5595e66c84cb6aa3af2635d8f374c57cce19d2074264e1c324cac7202',
    },
}
# Frozen generations whose input paths are bound to the original installation.
PRE_RELOCATION_AUDITORS = frozenset(HISTORICAL_DRIVERS) - {
    '5e353b91b90c9a36ec2671b7f8bbb164392d2f6df299680ea9b7be17968a184e', Z2_251_AUDITOR}


def record_format(config, current_auditor, current_driver):
    """Identify the native writer before interpreting missing or optional fields."""
    from . import charge_policy
    sources = config.get('source_snapshot_sha256') or {}
    auditor, driver = sources.get(AUDITOR), sources.get(DRIVER)
    policy = config.get('numerical_policy')
    has_charge_helper = 'geochemistry/v250/charge_policy.py' in sources
    version = config.get('record_format_version')
    if version == NATIVE_FORMAT:
        historical=(auditor,driver)==('cbbcb29daed5d5d01b1aac80d909e1a4465bc77bb210d0d9e6a1cead2ad8a223',
                                     'c4dcacb496b7710c043440f5ffc2f3324516725857dfbb36b39b92f906330757')
        previous_framework=auditor=='cbbcb29daed5d5d01b1aac80d909e1a4465bc77bb210d0d9e6a1cead2ad8a223' and driver in (
            '77360ed176a1ef7ebf9af339e786b3a79893a3a3b3161f64b866f1abc03a32d2',
            '75c6b6db8b5439f4d5af28a2a2715e248b95e3c539de5844e7036e264703868c',
            '58fee6312a5cd24f6975df25dcd18c87bc308e21111a804bac8ca9106dc81526',
            '7e0e49f8796edfd8ab447ff0f3db79499f554cecfd2694157698aca5e92dce21',
            '00710e08ae8073bfeeb967f6b242261757019c093f8cbbc14c7a50a828284add',
            'b7f4d38ae9fa4816b399f0e59815325496a6d8cf6fd72c111cb248a9050a143f',
            'e6270e1c4b51102ea50bed9655d6a2abd05b50adaa91a29da6d6a1d4714069c9',
            'e770cd45693add2c80a5777d3eb7ec4f6a4077aa3d3fe421fe839497ab8504ca')
        if not (historical or previous_framework) and (auditor != current_auditor or driver != current_driver):
            raise ValueError('Conflicting native record format and source identity')
        if ('checkpoint_mode' in config or 'geochemistry/v250/g1_checkpoint.py' in sources):
            from . import g1_checkpoint
            if (historical or config.get('checkpoint_mode')!=g1_checkpoint.MODE or
                    sources.get('geochemistry/v250/g1_checkpoint.py')!=sha256_file(Path(g1_checkpoint.__file__))):
                raise ValueError('Conflicting native checkpoint writer or mode')
        uses_charge = has_charge_helper
    elif version is None and driver in HISTORICAL_DRIVERS.get(auditor, ()):
        uses_charge = auditor == Z2_251_AUDITOR and has_charge_helper
        version = 'frreact.g1-native/1-z2' if uses_charge else 'frreact.g1-native/1'
        if has_charge_helper and auditor != Z2_251_AUDITOR:
            raise ValueError('Conflicting historical charge helper and writer identity')
    else:
        raise ValueError('Unknown native record format or frozen driver/auditor identity')
    if uses_charge:
        charge_policy.require_policy(policy)
        if sources['geochemistry/v250/charge_policy.py'] != sha256_file(Path(charge_policy.__file__)):
            raise ValueError('Conflicting charge policy source identity')
    elif policy is not None:
        raise ValueError('Charge policy conflicts with the native record format')
    return version


def audit_metadata(config, native_version, actual_auditor, element_rule, dispatcher):
    charge = config.get('numerical_policy')
    return dict(record_format_version=AUDIT_FORMAT, native_record_format=native_version,
                auditor_version=AUDITOR_VERSION if actual_auditor==dispatcher else 'frreact.g1-auditor/frozen',
                auditor_sha256=actual_auditor,dispatcher_version=AUDITOR_VERSION,dispatcher_sha256=dispatcher,
                producer_auditor_sha256=config['source_snapshot_sha256'][AUDITOR],
                element_audit_policy=element_rule, element_policy=config.get('element_balance_policy'),
                charge_policy=charge, numerical_policy=charge)


def check_audit_policy(config, result, audit, native_version, current_auditor, submitted_rule=None,
                       registered_original=False):
    """Read existing receipts without changing the original verdict or metadata."""
    source = config['source_snapshot_sha256'][AUDITOR]
    charge = config.get('numerical_policy')
    rules = {'recorded_stage_balance':'recorded_relative_and_solvent_floor_with_active_stock',
             'archive_default':'archive_default'}
    if submitted_rule is not None and (submitted_rule not in rules or
            audit.get('element_audit_policy') != rules[submitted_rule]):
        raise ValueError('Audit element gate differs from the submitted rule')
    if audit.get('record_format_version') is not None:
        if (source in PRE_RELOCATION_AUDITORS) != (audit.get('readback_method')=='registered_frozen_verdict'):
            raise ValueError('Conflicting historical audit readback method')
        expected = audit_metadata(config, native_version, audit.get('auditor_sha256'), audit['element_audit_policy'],current_auditor)
        if (any(k not in audit or audit[k] != v for k, v in expected.items()) or
                audit.get('auditor_sha256') != (source if native_version=='frreact.g1-native/1' and source!=Z2_251_AUDITOR else current_auditor)):
            raise ValueError('Conflicting audit format, auditor or policy identity')
    else:
        if source in UNTAGGED_AUDITORS:
            valid_identity = registered_original and 'auditor_sha256' not in audit
        else:
            valid_identity = source in HISTORICAL_DRIVERS and audit.get('auditor_sha256') == source
        if not valid_identity:
            raise ValueError('Unknown historical audit identity')
        saved = audit.get('numerical_policy')
        # The 2.5.1 auditor reused its policy variable for the recorded element gate.
        known_alias = (source == Z2_251_AUDITOR and audit.get('element_audit_policy') ==
                       'recorded_relative_and_solvent_floor_with_active_stock' and
                       saved == config['element_balance_policy']['stage'])
        if saved != charge and not known_alias:
            raise ValueError('Conflicting historical audit policy')
    accepted = [r for r in result['stages'] if r['state']=='ACCEPTED']
    count = audit.get('verified_new_stages')
    if count is None and source == EARLY_REPLAY_AUDITOR and not config.get('restart'):
        count = len(audit['verified_stages'])
    if not accepted or count != len(accepted):
        raise ValueError('Audit does not cover the accepted native prefix')
    owned = audit['verified_stages'][-len(accepted):]
    for row, verified in zip(accepted, owned, strict=True):
        if row['stage'] != verified['stage']:
            raise ValueError('Conflicting audited native stage')
        for item in (row, verified):
            if charge:
                if (item.get('cumulative_charge') or {}).get('policy_version') != charge['version']:
                    raise ValueError('Missing or conflicting per-update charge policy')
            elif 'cumulative_charge' in item:
                raise ValueError('Unexpected charge metadata on historical update')

def inspect_native(run, config, root, case):
    sources = config.get('source_snapshot_sha256')
    core = entrypoint_dir(root)
    entries = verify(run, sources, root, case)
    version = record_format(config, sha256_file(core/AUDITOR), sha256_file(core/DRIVER))
    # Project-owned checkpoints have an independently registered submission.
    job = run.parent.parent
    mode = None
    if run.parent.name == 'fields' and (job/'run_manifest.json').is_file():
        manifest = json.loads((job/'run_manifest.json').read_bytes())
        assets = {a['path']: a['sha256'] for a in manifest['artifacts']}
        replay = sources[AUDITOR]==EARLY_REPLAY_AUDITOR and manifest['scenario_id']=='v250_g1_representative_replay'
        submission = 'diagnostics/g1_replay_submission.json' if replay else 'diagnostics/g1_event_plan.json'
        if submission not in assets:
            raise ValueError('Missing registered native submission')
        for member in ('fields/g1_native/configuration.json','fields/g1_native/result.json',
                       submission):
            if member in assets and sha256_file(local_file(job,member)) != assets[member]:
                raise ValueError(f'Conflicting registered checkpoint identity: {member}')
        plan = json.loads(local_file(job,submission).read_bytes())
        mode = plan.get('element_audit_policy')
        if mode is None and sources[AUDITOR] not in UNTAGGED_AUDITORS:
            raise ValueError('Missing submitted element audit rule')
        if (plan['sha256']['auditor'] != sources[AUDITOR] or plan['sha256']['driver'] != sources[DRIVER]
                or plan.get('numerical_policy') != config.get('numerical_policy')
                or plan['submission_identity'] != manifest['parameters']['submission_identity' if replay else 'event_identity']):
            raise ValueError('Conflicting recorded submission and native configuration')
    return version, entries[AUDITOR], mode


def registered_frozen_receipt(run, config, submitted_rule=None):
    """Read a pre-relocation verdict against registered manifest, fields and native shards."""
    from project_results.locations import recorded_path
    source = config['source_snapshot_sha256'][AUDITOR]
    job = run.parent.parent
    manifest = json.loads(local_file(job,'run_manifest.json').read_bytes())
    if source not in PRE_RELOCATION_AUDITORS or manifest['status'] != 'COMPLETED':
        raise ValueError('A frozen verdict requires a completed registered historical checkpoint')
    assets = {a['path']:a['sha256'] for a in manifest['artifacts']}
    def registered(member, native_sha=None):
        path = local_file(job,member)
        expected = assets.get(member)
        if (native_sha is not None and native_sha != expected) or sha256_file(path) != expected:
            raise ValueError(f'Unverified historical audit input: {member}')
        return path
    cfg = registered('fields/g1_native/configuration.json')
    result = registered('fields/g1_native/result.json')
    original = registered('fields/g1_audit/audit.json')
    proof = json.loads(original.read_bytes())
    if (proof['configuration_sha256'] != sha256_file(cfg) or proof['source_sha256'] != sha256_file(result)
            or recorded_path(proof['source']).resolve() != run.resolve()):
        raise ValueError('Historical audit does not identify this native checkpoint')
    document = json.loads(result.read_bytes())
    check_audit_policy(config,document,proof,'frreact.g1-native/1',source,submitted_rule,registered_original=True)
    fields = []
    for row in document['stages']:
        if row['state'] != 'ACCEPTED':
            continue
        for shard in row['shards']:
            for item in (shard,shard.get('rock_sr_tracer'),shard.get('inlet_sources')):
                if item:
                    registered('fields/g1_native/'+item['archive'],item['sha256'])
        face = row.get('boundary_transport',{}).get('faces')
        if face:
            registered('fields/g1_native/'+face['archive'],face['sha256'])
        fields.append(registered('fields/g1_audit/'+row['stage']+'.npz'))
    if source in UNTAGGED_AUDITORS:
        rule = ('frozen_scientific_precision' if source==EARLY_EVENT_AUDITOR and
                config.get('scientific_precision') else 'archive_default')
    else:
        rule = proof['element_audit_policy']
    return proof, fields, rule
