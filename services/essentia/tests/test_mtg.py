# SPDX-License-Identifier: AGPL-3.0-only
"""The model bookkeeping of mtg.py with fake predictions: no weights needed."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import mtg


def block():
    return {'classifiers': {}, 'regressions': {}}


def test_head_name():
    assert mtg.head_name('genre_discogs400-discogs-effnet-1', 'discogs-effnet-bs64-1') == 'genre_discogs400'
    assert mtg.head_name('approachability_2c-discogs-effnet-1', 'discogs-effnet-bs64-1') == 'approachability_2c'
    assert mtg.head_name('deam-msd-musicnn-2', 'msd-musicnn-1') == 'deam'


def test_positive_class():
    assert mtg.positive(['happy', 'non_happy']) == 'happy'
    assert mtg.positive(['not_danceable', 'danceable']) == 'danceable'
    assert mtg.positive(['not approachable', 'approachable']) == 'approachable'
    assert mtg.positive(['instrumental', 'voice']) == 'instrumental'


def test_gendered_labels_are_dropped():
    classes = ['rock', 'female vocalists', 'male vocalists', 'pop', 'female vocalist', 'woman', 'instrumental']
    tags = mtg.top(classes, np.array([.1, .9, .8, .5, .7, .6, .2]), 10)
    assert [t['label'] for t in tags] == ['pop', 'instrumental', 'rock']
    assert mtg.GENDERED.search('gender') and mtg.GENDERED.search('Female') and not mtg.GENDERED.search('instrumental')


def test_binary_head():
    out, warnings = block(), []
    pred = np.array([[.2, .8], [.4, .6]])
    mtg.Models('x').collect(out, 'mood_happy', 'mood_happy-discogs-effnet-1', ['happy', 'non_happy'], 'Softmax', pred, warnings)
    c = out['classifiers']['mood_happy']
    assert c['label'] == 'happy' and abs(c['score'] - .3) < 1e-9 and c['classes'] == {'happy': .3, 'non_happy': .7}
    assert c['shares'] == {'happy': 0.0, 'non_happy': 1.0}
    assert not warnings


def test_regression_head():
    out, warnings = block(), []
    mtg.Models('x').collect(out, 'deam', 'deam-msd-musicnn-2', ['valence', 'arousal'], 'Identity',
                            np.array([[5., 4.], [6., 4.]]), warnings)
    assert out['regressions']['deam']['values'] == {'valence': 5.5, 'arousal': 4.0}
    assert out['regressions']['deam']['std']['valence'] == .5


def test_genres_and_styles():
    out, warnings = block(), []
    classes = ['Rock---Indie Rock', 'Electronic---House', 'Rock---Punk']
    mtg.Models('x').collect(out, 'genre_discogs400', 'f', classes, 'Sigmoid', np.array([[.6, .3, .2]]), warnings)
    assert out['subgenres'][0] == {'label': 'Indie Rock', 'parent': 'Rock', 'score': .6}
    assert out['genres'] == [{'label': 'Rock', 'score': .6}, {'label': 'Electronic', 'score': .3}]


def test_groups_and_unknown_heads():
    out, warnings = block(), []
    m = mtg.Models('x')
    m.collect(out, 'mtg_jamendo_instrument', 'f', ['piano', 'voice'], 'Sigmoid', np.array([[.1, .7]]), warnings)
    m.collect(out, 'some_new_tagger', 'f', ['a', 'b'], 'Sigmoid', np.array([[.1, .7]]), warnings)
    m.collect(out, 'moods_mirex', 'f', ['a', 'b', 'c'], 'Softmax', np.array([[.1, .7, .2]]), warnings)
    assert out['instruments'][0]['label'] == 'voice'
    assert out['other']['some_new_tagger'][0]['label'] == 'b'
    assert out['categories']['moods_mirex']['classes'][0]['label'] == 'b'


def test_invalid_predictions_are_warnings():
    out, warnings = block(), []
    m = mtg.Models('x')
    m.collect(out, 'a', 'a-file', ['x', 'y'], 'Sigmoid', np.array([[.1, .2, .3]]), warnings)
    m.collect(out, 'b', 'b-file', ['x', 'y'], 'Sigmoid', np.array([[np.nan, .2]]), warnings)
    assert [w['stage'] for w in warnings] == ['a-file', 'b-file'] and 'a' not in out and 'other' not in out


def test_vocals_from_voice_instrumental():
    out = block()
    out['classifiers']['voice_instrumental'] = {'classes': {'instrumental': .9, 'voice': .1}}
    mtg.Models('x').derive(out)
    assert out['vocals'] == [{'label': 'instrumental', 'score': .9}, {'label': 'voice', 'score': .1}]


def test_missing_folder_is_a_warning():
    class ES:
        TensorflowPredict2D = object

    m = mtg.Models('/nonexistent/models')
    m.load(ES)
    assert not m.ready() and 'download.py' in m.warnings[0]
