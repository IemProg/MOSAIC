import numpy as np

from mosaic import modes as md


def test_case_pattern():
    assert md.case_pattern("HELLO WORLD") == "upper"
    assert md.case_pattern("hello world") == "lower"
    assert md.case_pattern("Hello World 2024") == "title"
    assert md.case_pattern("HeLLo") == "mixed"
    assert md.case_pattern("2024") == "none"


def test_geneval_key_two_objects_and_open_colour():
    meta = {"tag": "two_object", "include": [{"class": "dog", "count": 1}, {"class": "cat", "count": 1}]}
    row = {"correct": True, "sig": "cat:1:white;dog:1:brown#cat|right of|dog",
           "dets": {"dog": [[0, 0, 100, 100, 0.9]], "cat": [[300, 0, 500, 200, 0.8]]}}
    k = md.geneval_mode_key(meta, row)
    assert k == "L:left of|<0.5/C:dog=brown/C:cat=white"
    assert md.geneval_mode_key(meta, dict(row, correct=False)) is None
    meta1 = {"tag": "colors", "include": [{"class": "dog", "count": 1, "color": "brown"}]}
    k1 = md.geneval_mode_key(meta1, {"correct": True, "sig": "dog:1:brown", "dets": {"dog": [[0, 0, 100, 100, 0.9]]}})
    assert k1 == "L:00|<0.1"          # colour specified by the prompt -> not a mode component


def test_ocr_key_and_labels():
    row = {"correct": True, "ocr": "SALE", "lines": [[[10, 10, 100, 10, 100, 50, 10, 50], "SALE", 0.9]], "size": [512, 512]}
    assert md.ocr_mode_key(row) == "P:00/K:upper"
    lab = md.mode_labels({"S": ["a", None, "b"], "C": ["b", "a"]})
    assert lab["S"][1] == -1 and lab["S"][0] == lab["C"][1] and lab["S"][2] == lab["C"][0]
    e = {"S": np.array([[1, 0], [0, 1], [1, 0.01]], float), "C": np.array([[0, 1], [1, 0]], float)}
    lab = md.mode_labels({"S": ["a", "a", "a"], "C": ["a", "a"]}, e, 0.1)
    assert lab["S"][0] == lab["S"][2] == lab["C"][1] and lab["S"][1] == lab["C"][0] != lab["S"][0]


def test_hash_stable():
    assert md.modes_hash() == md.modes_hash() and len(md.modes_hash()) == 64
