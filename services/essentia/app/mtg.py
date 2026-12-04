# SPDX-License-Identifier: AGPL-3.0-only
"""The MTG models of https://essentia.upf.edu/models.html, loaded once.

Every model in ESSENTIA_MODELS_DIR is <name>.pb + <name>.json. The json of
the MTG says which Essentia algorithm runs the graph, its input and
output nodes and the class labels, so nothing about a model is hardcoded
here: an extractor is a json whose inference.algorithm is one of
EXTRACTORS, a head is a TensorflowPredict2D json that names its
embedding_model. Dropping more files into the folder wires more models.

Scores are raw model outputs averaged over the patches of the track:
sigmoid and softmax activations, not calibrated probabilities.
"""
import hashlib
import json
import os
import re
import threading

import numpy as np

SAMPLE_RATE = 16000  # every supported model takes 16 kHz mono

# Essentia algorithms that turn audio into embeddings
EXTRACTORS = ('TensorflowPredictEffnetDiscogs', 'TensorflowPredictMusiCNN',
              'TensorflowPredictVGGish', 'TensorflowPredictMAEST')

# AIR never infers demographics of a performer from the voice: gender
# models are not loaded and gendered labels are dropped from tag lists.
GENDERED = re.compile(r'gender|\b(fe)?males?\b|\bwom[ae]n\b|\bm[ae]n\b|\bgirls?\b|\bboys?\b', re.I)

# multi-label heads that feed a named list of the answer
GROUPS = {
    'genre_discogs400': 'genres',
    'mtg_jamendo_instrument': 'instruments',
    'mtg_jamendo_moodtheme': 'moods',
    'mtg_jamendo_genre': 'jamendo_genres',
    'mtg_jamendo_top50tags': 'tags',
}
TOP = int(os.getenv('ESSENTIA_TOP_TAGS', '15'))

# heads that are not loaded even when their files are in the folder.
# tonal_atonal-discogs-effnet-1 called every test track (pop, house, a
# piano ballad) "atonal" at 0.96..0.99 with the labels of its json.
SKIP = {h.strip() for h in os.getenv('ESSENTIA_SKIP_HEADS', 'tonal_atonal').split(',') if h.strip()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def output_node(schema, purpose):
    """The output node of the json with the given purpose."""
    for o in schema.get('outputs', []):
        if o.get('output_purpose') == purpose:
            return o
    return None


def head_name(stem, extractor):
    """genre_discogs400-discogs-effnet-1 -> genre_discogs400."""
    family = extractor.rsplit('-', 1)[0]  # the heads of discogs-effnet-bs64-1 are named ...-discogs-effnet-1
    for cut in (extractor, family, family.rsplit('-', 1)[0]):
        i = stem.find('-' + cut)
        if i > 0:
            return stem[:i]
    return stem


def positive(classes):
    """The positive class of a two-class head: not non_x / not_x / 'not x'."""
    for c in classes:
        if not re.match(r'(non|not)[_ ]', c):
            return c
    return classes[0]


def top(classes, scores, n):
    """The n best labels without gendered ones."""
    order = np.argsort(-scores)
    out = []
    for i in order:
        if GENDERED.search(classes[i]):
            continue
        out.append({'label': classes[i], 'score': round(float(scores[i]), 4)})
        if len(out) == n:
            break
    return out


class Models:
    """All extractors and heads found in the models folder."""

    def __init__(self, directory, only=None):
        self.directory = directory
        self.only = only  # extractor names to load, None is all
        self.extractors = {}
        self.heads = []
        self.warnings = []
        self.lock = threading.Lock()  # the predictors are not reentrant

    def load(self, es):
        """Reads every json of the folder and builds its predictor."""
        if not hasattr(es, 'TensorflowPredict2D'):
            self.warnings.append('essentia is built without TensorFlow: no models (install essentia-tensorflow)')
            return
        if not os.path.isdir(self.directory):
            self.warnings.append('models folder not found: run download.py')
            return

        metas = {}
        for file in sorted(os.listdir(self.directory)):
            stem, ext = os.path.splitext(file)
            if ext != '.json' or stem == 'manifest':
                continue
            try:
                with open(os.path.join(self.directory, file), encoding='utf-8') as f:
                    metas[stem] = json.load(f)
            except (OSError, ValueError) as exc:
                self.warnings.append(f'{file}: unreadable ({exc})')

        # extractors first: the heads refer to them
        for stem, meta in metas.items():
            algorithm = meta.get('inference', {}).get('algorithm', '')
            if algorithm not in EXTRACTORS:
                continue
            if self.only is not None and stem not in self.only:
                continue
            try:
                self.extractors[stem] = self.extractor(es, stem, meta, algorithm)
            except Exception as exc:
                self.warnings.append(f'{stem}: not loaded ({str(exc)[:200]})')

        for stem, meta in metas.items():
            inference = meta.get('inference', {})
            if inference.get('algorithm') != 'TensorflowPredict2D':
                continue
            parent = inference.get('embedding_model', {}).get('model_name', '')
            if parent not in self.extractors:
                continue
            name = head_name(stem, parent)
            if GENDERED.search(name) or GENDERED.search(' '.join(meta.get('classes', []))) and len(meta.get('classes', [])) <= 2:
                self.warnings.append(f'{stem}: gender models are never loaded')
                continue
            if name in SKIP:
                continue
            try:
                self.heads.append(self.head(es, stem, name, parent, meta))
            except Exception as exc:
                self.warnings.append(f'{stem}: not loaded ({str(exc)[:200]})')

        self.taggers()

    def extractor(self, es, stem, meta, algorithm):
        """An embedding model, and its own tagger when the graph has one."""
        pb = os.path.join(self.directory, stem + '.pb')
        if not os.path.isfile(pb):
            raise FileNotFoundError(stem + '.pb is missing')
        schema = meta['schema']
        node = output_node(schema, 'embeddings')
        if node is None:
            raise ValueError('no embeddings output in the json')

        cls = getattr(es, algorithm)
        item = {'name': stem, 'algorithm': algorithm, 'sha256': sha256(pb), 'classes': list(meta.get('classes', [])),
                'embed': cls(graphFilename=pb, output=node['name']), 'tagger': None, 'tagger_op': ''}

        pred = output_node(schema, 'predictions')
        if pred is not None and item['classes']:
            item['tagger_node'], item['tagger_op'], item['tagger_cls'], item['pb'] = pred['name'], pred.get('op', ''), cls, pb
        return item

    def head(self, es, stem, name, parent, meta):
        """A classifier or a regressor on the embeddings of parent."""
        pb = os.path.join(self.directory, stem + '.pb')
        if not os.path.isfile(pb):
            raise FileNotFoundError(stem + '.pb is missing')
        schema = meta['schema']
        node = output_node(schema, 'predictions')
        classes = list(meta.get('classes', []))
        if node is None or not classes:
            raise ValueError('no predictions output or classes in the json')

        predict = es.TensorflowPredict2D(graphFilename=pb, input=schema['inputs'][0]['name'], output=node['name'])
        return {'name': name, 'file': stem, 'parent': parent, 'classes': classes, 'op': node.get('op', ''),
                'version': str(meta.get('version', '')), 'predict': predict}

    def ready(self):
        return bool(self.extractors)

    def describe(self):
        """What is loaded, for /ready and /v1/capabilities."""
        return {
            'extractors': [{'name': e['name'], 'algorithm': e['algorithm'], 'sha256': e['sha256']}
                           for e in self.extractors.values()],
            'heads': [{'name': h['name'], 'file': h['file'], 'on': h['parent'], 'classes': len(h['classes'])}
                      for h in self.heads],
            'warnings': list(self.warnings),
        }

    def taggers(self):
        """Own taggers of the extractors, unless a head has the same labels."""
        for e in self.extractors.values():
            if e.get('tagger_node') and e['tagger'] is None:
                if any(h['parent'] == e['name'] and h['classes'] == e['classes'] for h in self.heads):
                    e['tagger_node'] = None
                    continue
                e['tagger'] = e['tagger_cls'](graphFilename=e['pb'], output=e['tagger_node'])

    def run(self, audio16, check=lambda: None):
        """Every model on 16 kHz mono audio: (models block, embeddings, warnings)."""
        out = {'score_type': 'model_output', 'extractors': [], 'classifiers': {}, 'regressions': {}}
        embeddings, warnings = [], []

        with self.lock:
            for e in self.extractors.values():
                check()
                emb = np.asarray(e['embed'](audio16), dtype=np.float32)
                # MAEST answers (patches, 1, tokens, d): tokens are mean pooled
                while emb.ndim > 2:
                    emb = emb.mean(axis=-2) if emb.shape[-2] != 1 else emb.squeeze(-2)
                if emb.ndim != 2 or emb.shape[0] == 0 or not np.isfinite(emb).all():
                    warnings.append({'stage': e['name'], 'message': 'no valid embeddings (audio too short?)'})
                    continue

                version = e['sha256'][:12]
                out['extractors'].append({'name': e['name'], 'algorithm': e['algorithm'], 'version': version,
                                          'patches': int(emb.shape[0]), 'dimensions': int(emb.shape[1])})

                mean = emb.mean(axis=0)
                norm = float(np.linalg.norm(mean))
                if norm > 0 and np.isfinite(norm):
                    embeddings.append({'type': 'audio', 'model': e['name'], 'version': version,
                                       'dimensions': int(mean.size), 'normalized': True,
                                       'aggregation': 'mean_pooling', 'segments': int(emb.shape[0]),
                                       'vector': [float(x) for x in (mean / norm)]})
                else:
                    warnings.append({'stage': e['name'], 'message': 'zero embedding skipped'})

                if e['tagger'] is not None:
                    check()
                    self.collect(out, e['name'] + '_tags', e['name'], e['classes'], e['tagger_op'],
                                 np.asarray(e['tagger'](audio16), dtype=np.float64), warnings)

                for h in self.heads:
                    if h['parent'] != e['name']:
                        continue
                    check()
                    self.collect(out, h['name'], h['file'], h['classes'], h['op'],
                                 np.asarray(h['predict'](emb), dtype=np.float64), warnings)

        self.derive(out)
        return out, embeddings, warnings

    def collect(self, out, name, file, classes, op, pred, warnings):
        """Files the mean prediction of one model by the kind of its output."""
        while pred.ndim > 2:
            pred = pred.squeeze(1) if pred.shape[1] == 1 else pred.mean(axis=1)
        if pred.ndim != 2 or pred.shape[0] == 0 or not np.isfinite(pred).all():
            warnings.append({'stage': file, 'message': 'no valid predictions'})
            return
        if pred.shape[1] != len(classes):
            warnings.append({'stage': file, 'message': f'{pred.shape[1]} outputs for {len(classes)} labels: skipped'})
            return

        mean = pred.mean(axis=0)
        kind = op.lower()

        if kind in ('linear', 'identity'):
            out['regressions'][name] = {'model': file, 'values': {c: round(float(mean[i]), 4) for i, c in enumerate(classes)},
                                        'std': {c: round(float(pred[:, i].std()), 4) for i, c in enumerate(classes)}}
        elif kind == 'softmax' and len(classes) == 2:
            pos = positive(classes)
            wins = pred.argmax(axis=1)
            out['classifiers'][name] = {'model': file, 'label': pos, 'score': round(float(mean[classes.index(pos)]), 4),
                                        'classes': {c: round(float(mean[i]), 4) for i, c in enumerate(classes)},
                                        # share of the patches (about a second each) where the class wins
                                        'shares': {c: round(float((wins == i).mean()), 4) for i, c in enumerate(classes)}}
        elif kind == 'softmax':
            out.setdefault('categories', {})[name] = {'model': file, 'classes': top(classes, mean, len(classes))}
        elif name == 'genre_discogs400':
            self.genres(out, classes, mean)
        elif name in GROUPS:
            out[GROUPS[name]] = top(classes, mean, TOP)
        else:
            out.setdefault('other', {})[name] = top(classes, mean, TOP)

    def genres(self, out, classes, mean):
        """Discogs 'Electronic---Ambient': styles, and genres as their best style."""
        styles = []
        for item in top(classes, mean, TOP):
            parent, _, style = item['label'].partition('---')
            styles.append({'label': (style or parent).strip(), 'parent': parent.strip(), 'score': item['score']})

        best = {}
        for s in styles:
            best[s['parent']] = max(best.get(s['parent'], 0.0), s['score'])
        out['subgenres'] = styles
        out['genres'] = [{'label': k, 'score': v} for k, v in sorted(best.items(), key=lambda x: -x[1])]

    def derive(self, out):
        """voice / instrumental as vocals tags, the stronger first."""
        vi = out['classifiers'].get('voice_instrumental', {}).get('classes', {})
        if 'voice' in vi and 'instrumental' in vi:
            out['vocals'] = sorted(({'label': k, 'score': vi[k]} for k in ('voice', 'instrumental')),
                                   key=lambda t: -t['score'])
