"""Reuse the 33 ordinary and 38 mental task definitions; no generated configs."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import importlib.util
import json
import subprocess
import sys

from BASELINES.common.runtime import ROOT, path
from utils.finetune_catalog import mental_core_tasks, read_tasks, task_data


@lru_cache(maxsize=1)
def mental_core_task_names():
    core = {'mental/' + task_id for task_id in mental_core_tasks(ROOT)}
    return tuple(name for name in task_catalog() if name in core)


@lru_cache(maxsize=1)
def task_catalog():
    rows = read_tasks(ROOT)
    # Keep the former audio-only, paired, then mental order for existing queues.
    group_order = {'classification': 0, 'multi_label_classification': 1, 'regression': 2}
    rows.sort(key=lambda row: (2 if row['scope'] == 'mental' else
                               1 if 'va' in row['modalities'].split('|') else 0,
                               group_order[row['task_type']] if row['scope'] != 'mental' else 0,
                               row['task_id']))
    tasks = {}
    for row in rows:
        prefix = 'mental' if row['scope'] == 'mental' else 'ordinary'
        name = prefix + '/' + row['task_id']
        if name in tasks:
            raise ValueError('Duplicate task: ' + name)
        data = task_data(row)
        # The old audio-only fragments omitted these defaults. Preserve the
        # serialized run configuration and checkpoint compatibility.
        if prefix == 'ordinary' and 'va' not in row['modalities'].split('|'):
            data.pop('datasets_weights')
            if row['task_type'] == 'regression':
                data.pop('num_class')
        tasks[name] = data
    return tasks


def task_config(base, name, modality, test=False):
    cfg = deepcopy(base)
    cfg['stage']='finetune'
    cfg['data'].update(deepcopy(task_catalog()[name]))
    cfg['data'].pop('num_class', None)
    cfg['data'].update(deepcopy(task_catalog()[name]))
    cfg['data']['num_sentence'] = 0
    cfg['data'].pop('sentence_eval_stride', None)
    cfg['model'].pop('instance_aggregator', None)
    cfg.pop('instance_protocol', None)
    cfg.pop('output', None)
    paired=all(Path(p).stem.endswith(('_SV','_LV')) for p in cfg['data']['datasets'])
    cfg['data']['cohort'] = 'paired' if paired or modality!='audio' else 'modality'
    cfg['task_name'] = name
    route='direct' if not cfg['model'].get('encoder_checkpoint') else ('scratch-pretrained' if cfg['model']['kind'] in ('audiomae','leavjepa','avsiam_large','socialmae') else 'continued-pretrained')
    cfg['experiment'] = route+'/'+name.split('/', 1)[-1]
    cfg['no_save'] = test
    if test:
        cfg['data'].update(limit=4, batch_size=1, num_workers=0)
        cfg.update(max_batches=1, stop_after_epoch=1)
    return cfg


def resource_errors(cfg,test=False):
    model = cfg['model']
    kind = model['kind']
    issues = []
    def weights(spec):
        if not spec.get('weights'):return
        target=path(spec['weights'])
        if not target.exists():issues.append('missing weights: '+str(target))
        elif target.is_dir() and not any(p.stat().st_size>1024 for pattern in ('*.safetensors','*.bin') for p in target.glob(pattern)):
            issues.append('missing model tensors in snapshot: '+str(target))
    weights(model)
    if model.get('encoder_checkpoint') and not test and not path(model['encoder_checkpoint']).exists():
        issues.append('missing research-pretrained encoder: '+str(path(model['encoder_checkpoint'])))
    for branch in ('audio', 'video'):
        if isinstance(model.get(branch), dict):
            weights(model[branch])
    requirements = dict(eat=['fairseq'], avhubert=['fairseq','python_speech_features'],
                        languagebind=['peft','pytorchvideo'])
    packages=list(requirements.get(kind,[]))
    if kind == 'wavjepa' and cfg.get('route') == 'continue_pretrain':
        packages += ['pytorch_lightning', 'webdataset']
    if kind == 'avhubert' and model.get('video_input', 'lips') == 'lips' and model.get('mouth_preprocessing'):
        packages += ['dlib', 'skimage']
    interpreter=cfg.get('python',sys.executable)
    if interpreter!=sys.executable:
        if not Path(interpreter).is_file():
            issues.append('missing compatible Python environment: '+interpreter)
            return issues
        probe='import importlib.util,importlib.metadata,json,sys; print(json.dumps(dict(missing=[p for p in sys.argv[1:] if importlib.util.find_spec(p) is None],transformers=importlib.metadata.version("transformers"))))'
        result=subprocess.run([interpreter,'-B','-c',probe,*packages],capture_output=True,text=True)
        if result.returncode:
            issues.append('compatible environment is incomplete: '+result.stderr.strip().splitlines()[-1])
            return issues
        environment=json.loads(result.stdout)
    else:
        from importlib.metadata import version
        environment=dict(missing=[p for p in packages if importlib.util.find_spec(p) is None],transformers=version('transformers'))
    for package in environment['missing']:issues.append('missing dependency: '+package)
    if kind=='languagebind':
        if not environment['transformers'].startswith('4.30.'):
            issues.append('official LanguageBind needs its compatible transformers 4.30 environment; installed '+environment['transformers'])
    if kind=='avhubert' and model.get('video_input', 'lips') == 'lips':
        if cfg['data'].get('video_column')=='lip_video_path':
            import csv
            for manifest in cfg['data']['datasets']:
                with path(manifest).open(encoding='utf-8-sig',newline='') as handle:
                    columns=csv.DictReader(handle).fieldnames or []
                if 'lip_video_path' not in columns:issues.append(str(manifest)+': no lip_video_path ROI input')
        else:
            assets=model.get('mouth_preprocessing',{})
            for key in ('predictor','detector','mean_face'):
                if not assets.get(key) or not path(assets[key]).is_file():issues.append('missing mouth preprocessing asset: '+key)
    return issues
