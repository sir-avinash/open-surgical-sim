"""Extract published registrations without importing PyBullet, Gym or hardware drivers.

The source catalogue reads SurRoL task files from the optional ``third_party/surrol`` directory; without it
``surgical-sim tasks`` lists the registered runtimes instead.
"""
import ast
import hashlib
from surgical_sim.assets import ROOT


# These classes exist in the pinned source without Gym registrations. Keep
# availability separate from published IDs and source episode horizons.
UNREGISTERED_VARIANTS={
    'surrol.tasks.match_board_org:MatchBoard':{
        'entry_point':'surgical_sim.envs.match_board_interactive:MatchBoard','input':'five-value yaw/jaw actions or source oracle'},
    'surrol.tasks.match_board_org:MatchBoardHaptic':{
        'entry_point':'surgical_sim.envs.match_board_interactive:MatchBoardHaptic','input':'injected right-hand reader mapped to yaw/jaw actions'},
    'surrol.tasks.match_board:MatchBoardFullDof':{
        'entry_point':'surgical_sim.envs.match_board_interactive:MatchBoardFullDof','input':'four-value action and absolute RCM-tip rotation matrix'},
    'surrol.tasks.match_board:MatchBoardHaptic':{
        'entry_point':'surgical_sim.envs.match_board_interactive:MatchBoardFullHaptic','input':'injected reader; matrix stepping remains explicit because source haptic output is incompatible'},
    'surrol.tasks.peg_board_org:PegBoard':{
        'entry_point':'surgical_sim.envs.peg_board_org:PegBoard','input':'explicit target index; five-value yaw/jaw actions or source oracle'},
    'surrol.tasks.peg_board_org:PegBoardHaptic':{
        'entry_point':'surgical_sim.envs.peg_board_org:PegBoardHaptic','input':'explicit target index; injected right-hand reader mapped to yaw/jaw actions'},
    'surrol.tasks.pick_and_place_org:PickAndPlace':{
        'entry_point':'surgical_sim.envs.pick_place_org:PickAndPlace','input':'five-value yaw/jaw actions or source oracle'},
    'surrol.tasks.pick_and_place_org:PickAndPlaceHaptic':{
        'entry_point':'surgical_sim.envs.pick_place_org:PickAndPlaceHaptic','input':'injected right-hand reader mapped to five-value yaw/jaw actions'},
    'surrol.tasks.peg_board:BiPegBoardFullDof':{
        'entry_point':'surgical_sim.envs.peg_board_full:BiPegBoardFullDof','input':'explicit target index; two actions and absolute RCM-tip rotation matrices'},
    'surrol.tasks.needle_the_rings_org:NeedleRings':{
        'entry_point':'surgical_sim.envs.needle_rings:NeedleRings','input':'ten-value oracle actions'},
    'surrol.tasks.needle_the_rings_org:NeedleRingsHaptic':{
        'entry_point':'surgical_sim.envs.needle_rings_haptic:NeedleRingsHaptic','input':'injected device sample readers'},
    'surrol.tasks.needle_the_rings:NeedleRingsFullDof':{
        'entry_point':'surgical_sim.envs.needle_rings_full_dof:NeedleRingsFullDof','input':'two actions and absolute RCM-tip rotation matrices'},
    'surrol.tasks.pick_and_place:PickAndPlaceFullDof':{
        'entry_point':'surgical_sim.envs.pick_place_full:PickAndPlaceFullDof','input':'four-value action and absolute RCM-tip rotation matrix'},
    'surrol.tasks.pick_and_place:PickAndPlaceHaptic':{
        'entry_point':'surgical_sim.envs.pick_place_full:PickAndPlaceHaptic','input':'injected reader; matrix stepping remains explicit because source haptic output is incompatible'},
}


def source_entry(source, entry_point):
    """Inspect pinned source without executing simulator or hardware imports.

    This establishes only a local class definition, not importability or runtime
    support. Missing Dev registrations must not resolve to main implementations.
    """
    if source not in ('main','dev'):raise ValueError('Unknown source revision')
    module,name=entry_point.split(':')
    if not module.startswith('surrol.tasks.') or not all(p.isidentifier() for p in module.split('.')):
        raise ValueError('Expected a SurRoL task module')
    path=ROOT/'third_party/surrol'/source/(module.replace('.','/')+'.py')
    if not path.is_file():return {'status':'missing-module','path':str(path.relative_to(ROOT))}
    tree=ast.parse(path.read_text())
    definition=next((n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name),None)
    result={'status':'class-defined' if definition else 'missing-class',
        'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    if definition is not None:
        imports={alias.asname or alias.name:f'{n.module}:{alias.name}'
                 for n in tree.body if isinstance(n,ast.ImportFrom) and n.module
                 for alias in n.names}
        result['line']=definition.lineno
        result['bases']=[ast.unparse(b) for b in definition.bases]
        result['imported_bases']={name:imports[name] for name in result['bases'] if name in imports}
        result['methods']=[n.name for n in definition.body if isinstance(n,ast.FunctionDef)]
    return result


def catalog():
    from surgical_sim.envs import runtime_spec
    records = []
    for source in ('main', 'dev'):
        path = ROOT / f'third_party/surrol/{source}/surrol/gym/__init__.py'
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'register':
                record = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
                spec=runtime_spec(record['id'],source)
                record.update(source=source,candidate=spec.candidate if spec else False,implementation=spec.implementation if spec else 'reference-only',
                    requires_isaac=spec.requires_isaac if spec else None,
                    nondeterministic=spec.nondeterministic if spec else None,
                    source_entry=source_entry(source,record['entry_point']))
                records.append(record)
    return records


def family_catalog():
    """Map the website's fourteen families to distinct pinned source variants."""
    registered=catalog()
    original=[('Needle Reach','NeedleReach-v0'),('Gauze Retrieve','GauzeRetrieve-v0'),
        ('Needle Pick','NeedlePick-v0'),('Needle Regrasp','NeedleRegrasp-v0'),
        ('ECM Reach','ECMReach-v0'),('MisOrient','MisOrient-v0'),
        ('Static Track','StaticTrack-v0'),('Active Track','ActiveTrack-v0'),
        ('Peg Transfer','PegTransfer-v0'),('Bimanual Peg Transfer','BiPegTransfer-v0')]
    families=[]
    for title,task_id in original:
        record=next(r for r in registered if r['source']=='main' and r['id']==task_id)
        families.append({'family':title,'variants':[record]})
    for title,prefix in [('Needle the Rings','needle_the_rings'),('Pick and Place','pick_and_place'),
                         ('Peg Board','peg_board'),('Match Board','match_board')]:
        variants=[]
        directory=ROOT/'third_party/surrol/dev/surrol/tasks'
        for path in sorted(directory.glob(prefix+'*.py')):
            for node in ast.parse(path.read_text()).body:
                if not isinstance(node,ast.ClassDef):continue
                entry=f'surrol.tasks.{path.stem}:{node.name}'
                registrations=[{'id':r['id'],'max_episode_steps':r['max_episode_steps']}
                               for r in registered if r['source']=='dev' and r['entry_point']==entry]
                runtime=UNREGISTERED_VARIANTS.get(entry)
                variants.append({'source':'dev','entry_point':entry,'registrations':registrations,
                    'implementation':next((r['implementation'] for r in registered
                        if r['source']=='dev' and r['entry_point']==entry),
                        'experimental-newton-runtime' if runtime else 'reference-only'),
                    'unregistered_runtime':dict(runtime,horizon_source='port rollout budget') if runtime else None,
                    'source_entry':source_entry('dev',entry)})
        families.append({'family':title,'variants':variants})
    return families
