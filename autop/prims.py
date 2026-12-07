"""Groups of jaxpr primitives, by how the calculus reads them."""
import math

# layout: an array's own values in another type, place or precision (each passes its input's array on),
SAME = {"convert_element_type", "copy", "copy_p", "device_put", "sharding_constraint", "reduce_precision",
        "stop_gradient", "optimization_barrier"}
# its entries in another shape, or repeated along new axes,
RESHAPE = {"reshape", "squeeze", "expand_dims", "broadcast_in_dim"}
# and its entries re-indexed: transposed, sliced, gathered, reversed
REINDEX = {"transpose", "slice", "dynamic_slice", "gather", "rev"}
LAYOUT = SAME | RESHAPE | REINDEX
# linear in their (first) operand: each of its terms passes through alone
LINEAR = LAYOUT | {"neg", "real", "imag", "reduce_sum", "cumsum", "pad", "reduce_window_sum", "select_and_scatter_add"}
# sums: their operands' terms collected
SUM = {"add", "sub", "add_any", "concatenate", "dynamic_update_slice", "scatter-add", "scatter_add", "scatter",
       "select_n", "split"}
# products: their operands' terms multiplied
PRODUCT = {"mul", "dot_general", "conv_general_dilated"}
# comparisons, and the logic of comparisons
COMPARE = ("gt", "lt", "ge", "le", "eq", "ne")
LOGIC = ("or", "and", "not", "xor")
# homogeneous functions of one value, by degree
HOMOGENEOUS = {"sqrt": 0.5, "rsqrt": -0.5, "cbrt": 1.0 / 3.0, "abs": 1.0, "square": 2.0, "sign": 0.0}
# and those whose terms pass to first order, x_M^y and y x_M^(y-1) x_r (sign's, of degree 0, have no first order), with
# the logarithm, scale-free as a degree 0 whose first order is x_r / x_M: log(x_M + x_r) = log x_M + x_r / x_M + ...
POWER = {**{k: y for k, y in HOMOGENEOUS.items() if k != "sign"}, "log": 0.0}
EXPONENTIAL = {"exp", "exp2"}
# transcendental functions of one value (Interp._rule_transcendental)
TRANSCENDENTAL = {"tanh", "logistic", "exp", "exp2", "log", "erf", "log1p", "expm1", "erfc", "atan", "sinh", "cosh",
                  "asinh", "sin", "cos", "tan", "erf_inv"}
# how fast a transcendental grows at either end of its range, phi(t) ~ e^(a t) as t grows and e^(b t) as it falls, as
# (a, b): of x + c log n (a logarithm's log n, R.logn) it is n^(a c) or n^(b c) times its value at order one
LOG_RATES = {"exp": (1.0, 1.0), "exp2": (math.log(2.0), math.log(2.0)), "expm1": (1.0, 0.0), "sinh": (1.0, -1.0),
             "cosh": (1.0, -1.0), "logistic": (0.0, 1.0)}
# entry by entry a piecewise polynomial of its float operands, so of one value where they all are
# (Interp.function_of_one: a sum with a coefficient, 1 + |u|, keeping its constant apart), a quotient by a coefficient
# besides
PIECEWISE = SAME | {"mul", "neg", "integer_pow", "square", "abs", "max", "min", "clamp", "add", "sub", "add_any"}
# entry by entry: each output entry a function of its operands' entries at one place, or one of them moved, so that on a
# table of a value's powers and scalars each case's (Interp.apply)
ENTRYWISE = PIECEWISE | LAYOUT | set(HOMOGENEOUS) | TRANSCENDENTAL | {"div", "pow"}
# instructions with a scale of their own (1); every other nonlinear instruction is homogeneous (or, the
# logarithm, covariant) and has none
OWN_SCALE = TRANSCENDENTAL - {"log"}
# transcendentals with phi(0) != 0
UNIT_AT_ZERO = {"exp", "exp2", "logistic", "erfc", "cos", "cosh"}
# a parameter's first use (the gauge reads its output), and what it passes through before one: layout (a lookup
# is a use) and its negation
GAUGE_USE = {"dot_general", "mul", "gather", "conv_general_dilated"}
GAUGE_LAYOUT = (LAYOUT - GAUGE_USE) | {"neg"}
# ops that keep an entrywise product of a matrix with an initial matrix whole, for a sum to read
KEEPS_ENTRYWISE = SAME | {"reduce_sum", "neg"}
# functions with phi(-x) = -phi(x): a mean-zero input gives a mean-zero output
ODD = ("tanh", "erf", "atan", "sinh", "asinh", "sin", "tan", "erf_inv", "cbrt", "sign")
# and with phi(-x) = phi(x): their slope is odd, with no mean of its own, only the one it takes on an input with a
# mean (records.phi); on a centered input they pair with it through nothing
EVEN = ("cos", "cosh", "abs")
# transcendentals with phi(0) = 0, neither odd nor even: a linear term and a mean from their quadratic one
# (Interp.vanishing)
VANISHING = ("expm1", "log1p")
# every transcendental but the logarithm is read by one of these
assert TRANSCENDENTAL - {"log"} <= set(ODD) | UNIT_AT_ZERO | set(VANISHING)
# a comparison's names where it is decided: at a typical step, or by whether a value it guards is an exact zero
DECIDED = ("true", "false")
# what a comparison passes through as a comparison: layout, and placing it among other entries
MOVES = LAYOUT | {"concatenate", "pad", "dynamic_update_slice"}
# integer instructions whose output from an indicator is a number (a count, sum(x > 0), a running count, a where of
# integers by a comparison), not bookkeeping
COUNTS = ("convert_element_type", "reduce_sum", "cumsum", "select_n")
# arithmetic that a literal's value passes through (Interp.note)
FOLD = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
        "pow": math.pow, "integer_pow": math.pow, "square": lambda a: a * a, "sqrt": math.sqrt,
        "rsqrt": lambda a: 1.0 / math.sqrt(a), "log": math.log, "log1p": math.log1p, "exp": math.exp,
        "exp2": lambda a: 2.0 ** a, "expm1": math.expm1}
# jax.random's samplers of distributions symmetric about zero, by the name of the function that draws (Interp.draw)
CENTERED_DRAWS = ("_normal", "_normal_real", "_rademacher", "_laplace", "_logistic")
SAFE_SMALL = 1.0001e-3          # a literal at most 1e-3 (float32's 0.001 is 1.00000005e-3) is a safeguard


def is_safeguard(x):
    """A magnitude that only guards a computation numerically and is taken in its limit: at most 1e-3 (an epsilon, a
    floor) or above 1e6 (a mask's sentinel, infinity)."""
    return x <= SAFE_SMALL or not x < 1e6
