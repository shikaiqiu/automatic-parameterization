"""The one-variable calculus (MATH.md §§2-6): one abstract record per program variable, with moments
computed when a sum needs them, as Tensor Programs power-count. It covers programs over vectors (one
scaled axis, possibly with fixed axes), initial Gaussian matrices and their learned outer products,
elementwise functions of a matrix (Adam), matrix functions through an eigendecomposition (Shampoo,
SOAP), convolutions, block-diagonal factors (Monarch), and scans of fixed or scaled length (layers,
recurrences, training steps).

Every record also carries its terms (degree parts, each a record): a product multiplies its operands'
terms, a sum collects them, and a nonlinear instruction records the terms of its input as a site and
starts its output as one fresh term (Interp.nonlinear). The principle is read off the sites
(program.site_requirements).

A vector's record holds its scale s (the log-size of an entry, in the width symbol), the scale m of
its mean (NEG when it is mean-zero), and its dependences on fresh Gaussians, z -> (d, db): d the size
of the part of the vector that depends on z, db the size of its mean derivative times z's own size
(Stein's coefficient, which covariances and the Z-dot term use). A fresh Gaussian is a Gaussian
parameter vector or the Z-hat of an initial matrix applied to a vector. Two Z-hats of one matrix in
one orientation covary through their inputs' inner product (TP: Cov(Zhat^{Wx}, Zhat^{Wy}) is
sigma^2 x.y), and any other two fresh Gaussians are independent. Nothing is expanded into monomials:
a product's mean is its factors' covariance, and a sum over the width axis is coherent exactly when
the summand's mean leads.

Words, as the code uses them:
  origin        what a term comes from: the data, a parameter's initial value ('init:W') or learned change ('dW:W'), an
                objective's gradient ('grad:0'), an earlier nonlinear instruction's output ('tanh#3'), a coefficient
                (a hyperparameter 'hp:lr', a literal); records._origin
  degree vector a term's directions {origin or coefficient: degree} (the product x^2 has degree 2 in x's origin)
  term          one part of a value, (degree vector, record), in R.terms; Terms.degrees carries them through an
                instruction, records._pnorm caps how many a value keeps
  site          a nonlinear instruction's input, whose terms the principle compares (Interp.sites)
  requirement   one comparison at a site, as the search reads it (program.Requirement)

The modules: records.py (the values and how they add, scale and move, with their terms), products.py
(moments and products), terms.py (sites and terms), loops.py (scans), spectral.py (eigendecompositions) and
interp.py (the interpreter, one rule per primitive). The groups of primitives they read are the package's
prims.py, which the tracer and the symmetries read too."""
from .interp import Interp
from .records import MODE, NEG, D, Gen, R, Refused, Z
