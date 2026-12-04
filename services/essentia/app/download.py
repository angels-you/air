# SPDX-License-Identifier: AGPL-3.0-only
"""Installs the MTG model files into ESSENTIA_MODELS_DIR.

    python download.py                 the default sets (core, musicnn)
    python download.py core maest      chosen sets
    python download.py --list          what every set holds

Run it once (image build or an init job into the models volume): the
server never downloads anything. Every model is two files, <name>.pb and
<name>.json; the server reads the node names and the class labels from
the json, so any other model of https://essentia.upf.edu/models.html
that uses one of the supported algorithms can simply be dropped into the
folder.

The weights are CC BY-NC-SA 4.0 (non-commercial; a proprietary licence
is sold by the MTG). The gender classifier of the MTG is deliberately
not in the catalog: AIR never infers demographics from a voice.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

BASE = 'https://essentia.upf.edu/models'
LICENCE = 'CC BY-NC-SA 4.0 (MTG, https://essentia.upf.edu/models.html)'

EFFNET_HEADS = {
    'genre_discogs400': 'genre_discogs400',
    'mtg_jamendo_genre': 'mtg_jamendo_genre',
    'mtg_jamendo_instrument': 'mtg_jamendo_instrument',
    'mtg_jamendo_moodtheme': 'mtg_jamendo_moodtheme',
    'mtg_jamendo_top50tags': 'mtg_jamendo_top50tags',
    'mood_happy': 'mood_happy',
    'mood_sad': 'mood_sad',
    'mood_relaxed': 'mood_relaxed',
    'mood_aggressive': 'mood_aggressive',
    'mood_party': 'mood_party',
    'mood_acoustic': 'mood_acoustic',
    'mood_electronic': 'mood_electronic',
    'danceability': 'danceability',
    'voice_instrumental': 'voice_instrumental',
    'approachability': 'approachability_2c',
    'approachability ': 'approachability_regression',
    'engagement': 'engagement_2c',
    'engagement ': 'engagement_regression',
    'timbre': 'timbre',
    # tonal_atonal-discogs-effnet-1 is left out on purpose: with the labels
    # of its json it called every test track (pop, house, a piano ballad)
    # "atonal" at 0.96..0.99
}

# set -> paths under BASE without the extension
SETS = {
    # Discogs-EffNet: 1280-d embedding and every head trained on it
    'core': ['feature-extractors/discogs-effnet/discogs-effnet-bs64-1'] + [
        f'classification-heads/{folder.strip()}/{name}-discogs-effnet-1' for folder, name in EFFNET_HEADS.items()],
    # MusiCNN (MSD): 200-d embedding, 50 tags, arousal/valence and MIREX moods
    'musicnn': ['feature-extractors/musicnn/msd-musicnn-1',
                'classification-heads/deam/deam-msd-musicnn-2',
                'classification-heads/emomusic/emomusic-msd-musicnn-2',
                'classification-heads/muse/muse-msd-musicnn-2',
                'classification-heads/moods_mirex/moods_mirex-msd-musicnn-1'],
    # VGGish (AudioSet): 128-d embedding, 289 MB
    'vggish': ['feature-extractors/vggish/audioset-vggish-3'],
    # MAEST 30 s: 768-d embedding and 519 Discogs styles, 348 MB, slow on CPU
    'maest': ['feature-extractors/maest/discogs-maest-30s-pw-519l-2'],
}
DEFAULT = ['core', 'musicnn']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    """Downloads url to dest atomically; an existing file is kept."""
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        return False
    tmp = dest + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'essentia-worker'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            break
        except OSError as exc:  # the host of the MTG drops out now and then
            if attempt == 4:
                raise
            print(f'retry {os.path.basename(dest)}: {exc}', flush=True)
            time.sleep(5 * (attempt + 1))
    os.replace(tmp, dest)
    return True


def install(target, sets):
    os.makedirs(target, exist_ok=True)
    manifest_path = os.path.join(target, 'manifest.json')
    manifest = {'source': BASE, 'licence': LICENCE, 'files': {}}
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding='utf-8') as f:
            manifest['files'] = json.load(f).get('files', {})

    for name in sets:
        for rel in SETS[name]:
            for ext in ('json', 'pb'):
                file = os.path.basename(rel) + '.' + ext
                dest = os.path.join(target, file)
                new = fetch(f'{BASE}/{rel}.{ext}', dest)
                manifest['files'][file] = {'url': f'{BASE}/{rel}.{ext}', 'sha256': sha256(dest),
                                           'bytes': os.path.getsize(dest)}
                print(('fetched ' if new else 'present ') + file, flush=True)

    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print('licence of the weights: ' + LICENCE)


def main(argv=None):
    p = argparse.ArgumentParser(description='Install MTG Essentia models')
    p.add_argument('sets', nargs='*', help='sets to install: ' + ', '.join(SETS))
    p.add_argument('--dir', default=os.getenv('ESSENTIA_MODELS_DIR', '/models/essentia'))
    p.add_argument('--list', action='store_true')
    args = p.parse_args(argv)

    if args.list:
        for name, files in SETS.items():
            print(name + ('  (default)' if name in DEFAULT else ''))
            for rel in files:
                print('  ' + os.path.basename(rel))
        return 0

    sets = args.sets or DEFAULT
    unknown = [s for s in sets if s not in SETS]
    if unknown:
        p.error('unknown set(s): ' + ', '.join(unknown))
    install(args.dir, sets)
    return 0


if __name__ == '__main__':
    sys.exit(main())
