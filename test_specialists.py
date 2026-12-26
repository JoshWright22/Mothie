"""Small offline regression checks for ranking and edit extraction."""
import unittest

import torch

from repair import edit, propose
from science import words
from search import metrics, tokens


class SpecialistTests(unittest.TestCase):
    def test_token_boundaries(self):
        self.assertEqual(tokens(['getHTTPResponse_code']), ['get', 'http', 'response', 'code'])
        self.assertEqual(words('The planets', stem=True), {'planet'})

    def test_edit_boundaries(self):
        self.assertEqual(edit(('a', 'b'), 'a b c')[:2], ((), ('c',)))
        self.assertEqual(edit(('a', 'b'), 'a')[:2], (('b',), ()))
        self.assertEqual(edit(('a', 'b'), 'x b')[:2], (('a',), ('x',)))

    def test_vote_and_candidate_order(self):
        bank = [(('x', 'a', 'y'), 'x b y'), (('x', 'a', 'z'), 'x c z')]
        args = (('other', 'x', 'a', 'y'), [0, 1], [.85, .7], bank,
                [edit(row, fixed) for row, fixed in bank])
        result = propose(*args)
        candidates = propose(*args, features=True)
        self.assertEqual(result['consensus'], 'other x b y')
        self.assertEqual(next(iter(candidates)), result['consensus'])
        self.assertEqual(len(next(iter(candidates.values()))), 11)

    def test_uniform_ties(self):
        h = torch.tensor([0., 1., 1.5])
        scores = torch.ones((2, 2))
        got = metrics(scores, torch.tensor([0, 1]), h)
        self.assertEqual(got.tolist(), [[.75, .5, 1.]]*2)


if __name__ == '__main__':
    unittest.main()
