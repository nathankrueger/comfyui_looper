import pytest

from utils.simple_expr_eval import NameNotFoundException, SimpleExprEval, UnsupportedFunctionException


@pytest.mark.parametrize('expr', [
    'n % 7', 'n // 7', '+n', '-n', '2**3', 'pi',
    '0 < n < 10', '0 < n < 30', '1 < 2 < 3 < n', '30 > n > 25',
    'n != 0 and 5/n > 1', 'zero != 0 and 5/zero > 1', 'zero or 5', 'n and 7', 'not n',
    'n in [1, 20]', 'n not in [1, 20]', '0.8 if (n - offset) == 0 else 0.6',
])
def test_matches_python(expr):
    names = {'n': 20, 'offset': 20, 'zero': 0, 'pi': 3.141592653589793}
    assert SimpleExprEval(local_vars=names)(expr) == eval(expr, {}, names)


def test_unknown_names_and_functions_are_refused():
    with pytest.raises(NameNotFoundException):
        SimpleExprEval()('nope')
    with pytest.raises(UnsupportedFunctionException):
        SimpleExprEval()('open("x")')


def test_reset_locals_keeps_builtin_variables():
    evaluator = SimpleExprEval(local_vars={'n': 1})
    evaluator.reset_locals()
    assert evaluator('pi') > 3
