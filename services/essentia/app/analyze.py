# SPDX-License-Identifier: AGPL-3.0-only
"""Essentia analysis of one decoded track: signal processing and models.

The signal part needs no weights: tempo and beats (RhythmExtractor2013),
key and scale with three profiles (KeyExtractor), chords,
danceability (DFA), dynamic complexity and spectral statistics. The model
part is mtg.Models. Frame-level arrays never leave this module: only
statistics and the beat positions.
"""
import math
import time

import essentia
import essentia.standard as es
import numpy as np

import mtg

essentia.log.infoActive = False
essentia.log.warningActive = False

RATE = 44100             # the rhythm and key extractors expect 44.1 kHz
MIN_SECONDS = 3.0        # below this the estimates are meaningless
MAX_CONFIDENCE = 5.32    # top of the RhythmExtractor2013 multifeature confidence
KEY_PROFILES = ('edma', 'bgate', 'temperley')  # electronic, electronic, classical/pop
NOTES = ['A', 'A#', 'B', 'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#']  # HPCP bins start at A


class TooShort(ValueError):
    pass


def clean(value):
    """numpy to json types; NaN and Inf become null."""
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return value


def stats(x):
    a = np.asarray(x, dtype=np.float64)
    return {'mean': a.mean(axis=0), 'std': a.std(axis=0), 'min': a.min(axis=0), 'max': a.max(axis=0)}


def camelot(key, scale):
    aliases = {'Db': 'C#', 'Eb': 'D#', 'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#'}
    key = aliases.get(key, key)
    major = ['B', 'F#', 'C#', 'G#', 'D#', 'A#', 'F', 'C', 'G', 'D', 'A', 'E']
    minor = ['G#', 'D#', 'A#', 'F', 'C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#']
    keys = major if scale == 'major' else minor if scale == 'minor' else []
    return f'{keys.index(key) + 1}{"B" if scale == "major" else "A"}' if key in keys else None


def load(path):
    """The decoded wav as 44.1 kHz mono float32."""
    audio = es.MonoLoader(filename=path, sampleRate=RATE)()
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError('empty or non-finite decoded audio')
    return audio


def rhythm(audio, m):
    """Tempo, beats and how steady they are."""
    bpm, beats, confidence, _, intervals = es.RhythmExtractor2013(method='multifeature')(audio)
    ok = bpm > 0 and len(beats) >= 2
    r = {'bpm': float(bpm) if ok else None,
         'confidence': float(confidence) if ok else None,          # 0..5.32, above 3.5 is excellent
         'confidence_unit': min(max(float(confidence) / MAX_CONFIDENCE, 0.0), 1.0) if ok else None,
         'method': 'RhythmExtractor2013/multifeature',
         'beat_count': len(beats),
         'beats_seconds': np.round(beats, 3) if ok else [],
         'interval_seconds': stats(intervals) if len(intervals) else None}

    if len(intervals) >= 4:
        local = 60.0 / np.asarray(intervals, dtype=np.float64)
        r['tempo_variation_bpm'] = float(local.std())  # std of the beat-to-beat tempo
        p1, w1, s1, p2, w2, s2, _ = es.BpmHistogramDescriptors()(intervals)
        r['bpm_histogram'] = {'first_peak_bpm': p1, 'first_peak_weight': w1, 'first_peak_spread': s1,
                              'second_peak_bpm': p2 if w2 > 0 else None, 'second_peak_weight': w2,
                              'second_peak_spread': s2 if w2 > 0 else None}

    _, rate = es.OnsetRate()(audio)
    r['onset_rate'] = float(rate)  # onsets per second
    m['rhythm'] = r


def tonal(audio, m):
    """Key by three profiles; the majority reading is the answer."""
    readings = []
    for profile in KEY_PROFILES:
        k, scale, strength = es.KeyExtractor(sampleRate=RATE, profileType=profile)(audio)
        readings.append({'profile': profile, 'key': k, 'scale': scale, 'strength': float(strength),
                         'camelot': camelot(k, scale)})

    # strengths of different profiles are not one scale: the reading most
    # profiles agree on wins, the strength only breaks a tie
    def votes_of(r):
        return sum(1 for o in readings if (o['key'], o['scale']) == (r['key'], r['scale']))

    best = max(readings, key=lambda r: (votes_of(r), r['strength']))
    votes = votes_of(best)
    m['tonal'] = {'key': best['key'], 'scale': best['scale'], 'strength': best['strength'],
                  'camelot': best['camelot'], 'profile': best['profile'],
                  'profiles_agree': votes, 'profiles': readings}


def dynamics(audio, d):
    complexity, loudness = es.DynamicComplexity(sampleRate=RATE)(audio)
    d['dynamics'] = {'dynamic_complexity_db': complexity, 'loudness_db_estimate': loudness}


def dance(audio, m):
    value, _ = es.Danceability(sampleRate=RATE)(audio)
    m['danceability'] = {'value': value, 'method': 'essentia_dfa', 'range': '0..~3, not a 0..1 score'}


def frames(audio, m, d, stage):
    """One pass over the frames: spectral statistics, HPCP, chords.

    TuningFrequency is left out: exact on clean tones, but on four of six
    real mixes it answered the same 434.19 Hz (-23 cents)."""
    frame_size, hop = 4096, 2048
    window = es.Windowing(type='blackmanharris62')
    spectrum = es.Spectrum(size=frame_size)
    centroid = es.Centroid(range=RATE / 2)
    rolloff = es.RollOff(sampleRate=RATE)
    mfcc = es.MFCC(inputSize=frame_size // 2 + 1, sampleRate=RATE)
    flatness = es.Flatness()
    complexity = es.SpectralComplexity(sampleRate=RATE)
    zcr = es.ZeroCrossingRate()
    peaks = es.SpectralPeaks(sampleRate=RATE, minFrequency=40, maxFrequency=5000, maxPeaks=100,
                             magnitudeThreshold=0.00001, orderBy='magnitude')
    dissonance = es.Dissonance()
    hpcp = es.HPCP(size=12, sampleRate=RATE, minFrequency=40, maxFrequency=5000)

    names = ('centroid_hz', 'rolloff_hz', 'flatness', 'complexity', 'zcr', 'dissonance', 'mfcc', 'hpcp')
    values = {k: [] for k in names}
    for frame in es.FrameGenerator(audio, frameSize=frame_size, hopSize=hop, startFromZero=True):
        if np.max(np.abs(frame)) < 1e-7:
            continue
        sp = spectrum(window(frame))
        _, coeff = mfcc(sp)
        f, a = peaks(sp)
        # Dissonance wants the peaks by frequency, without the DC bin
        order = np.argsort(f)
        fs, as_ = f[order], a[order]
        keep = fs > 0
        row = (centroid(sp), rolloff(sp), flatness(sp), complexity(sp), zcr(frame),
               dissonance(fs[keep], as_[keep]) if keep.any() else 0.0, coeff, hpcp(f, a))
        for k, v in zip(names, row):
            values[k].append(v)

    if not values['hpcp']:
        return

    d['spectral'] = {k: stats(values[k]) for k in names if k != 'hpcp'}
    d['spectral'].update({'frame_size': frame_size, 'hop_size': hop, 'frames': len(values['hpcp'])})

    chroma = np.asarray(values['hpcp'], dtype=np.float32)
    mean = chroma.mean(axis=0)
    m.setdefault('tonal', {})
    m['tonal']['hpcp_mean'] = {'bins': NOTES, 'values': np.round(mean, 4)}

    def chords():
        # ChordsDetection assumes frameSize == 2 * hopSize
        names_, strength = es.ChordsDetection(sampleRate=RATE, hopSize=hop)(chroma)
        hist, number_rate, changes_rate, key, scale = es.ChordsDescriptors()(names_, 'C', 'major')
        names_ = list(names_)
        counts = sorted(((n, names_.count(n)) for n in set(names_)), key=lambda x: -x[1])
        m['chords'] = {'top': [{'chord': n, 'share': c / len(names_)} for n, c in counts[:8]],
                       'distinct': len(counts),
                       'changes_rate': changes_rate,   # share of frames where the chord changes
                       'number_rate': number_rate,     # share of chords used in more than 1% of the frames
                       'key': key, 'scale': scale,     # the most frequent chord and its mode
                       'strength': stats(strength) if len(strength) else None}

    stage('chords', chords)


def analyze(path, models=None, check=lambda: None):
    """The full answer for one decoded file; check may raise to stop between stages."""
    audio = load(path)
    duration = len(audio) / RATE
    if duration < MIN_SECONDS:
        raise TooShort(f'essentia needs at least {MIN_SECONDS:g} s of audio')

    result = {'schema_version': 2, 'provider': 'essentia', 'version': essentia.__version__, 'status': 'complete',
              'technical': {'analysis_sample_rate_hz': RATE, 'analysis_channels': 1, 'duration_seconds': duration},
              'music': {}, 'descriptors': {}, 'models': None, 'embeddings': [], 'warnings': [], 'timings_ms': {}}
    m, d = result['music'], result['descriptors']

    def stage(name, fn):
        check()
        started = time.monotonic()
        try:
            fn()
        except TimeoutError:
            raise
        except Exception as exc:
            result['warnings'].append({'stage': name, 'message': str(exc)[:300]})
        result['timings_ms'][name] = round((time.monotonic() - started) * 1000)

    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(audio)))
    d['signal'] = {'mono_rms_dbfs': 20 * math.log10(rms) if rms else None,
                   'mono_peak_dbfs': 20 * math.log10(peak) if peak else None}

    if peak < 1e-7:
        result['warnings'].append({'stage': 'signal', 'message': 'silent audio; musical estimates unavailable'})
    else:
        stage('rhythm', lambda: rhythm(audio, m))
        stage('key', lambda: tonal(audio, m))
        stage('dynamics', lambda: dynamics(audio, d))
        stage('danceability', lambda: dance(audio, m))
        stage('frames', lambda: frames(audio, m, d, stage))

        if models is not None and models.ready():
            def run():
                audio16 = es.Resample(inputSampleRate=RATE, outputSampleRate=mtg.SAMPLE_RATE, quality=4)(audio)
                block, embeddings, warnings = models.run(audio16, check)
                result['models'] = block
                result['embeddings'] = embeddings
                result['warnings'] += warnings
            stage('models', run)

    # without any model the answer is signal processing only: say why
    if models is not None and not models.ready():
        result['warnings'] += [{'stage': 'models', 'message': w} for w in models.warnings]
    if result['warnings']:
        result['status'] = 'partial'
    return clean(result)
