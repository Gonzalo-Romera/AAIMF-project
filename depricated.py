import jax
import optax
import opt_einsum
import numpy as np
import equinox as eqx
import jax.numpy as jnp
import matplotlib.pyplot as plt
from collections.abc import Callable
from typing import Literal, Any
from jaxtyping import Array, PRNGKeyArray, ArrayLike
from jax._src.typing import DTypeLike
from jax._src.lax.lax import PrecisionLike
from functools import partial

def exponents(
    degree: int,
    minval: ArrayLike = jnp.zeros(1),
    maxval: ArrayLike = jnp.ones(1)
) -> tuple[Array, Array]:
    """
    Returns a matrix with rows all integer arrays in
    `{0, 1, ..., degree - 1}**len(minval)` and evaluates the integral of
    `lambda x: x**e` for all e in `{0, 1, ..., degree - 1}^len(minval)`.
    
    Args:
        degree: integer upper bound for the entries of the output matrix.
        minval: lower bounds for integration.
        maxval: upper bounds for integration.

    Returns:
        A matrix whose rows are all the integer arrays with entries between `0`
        and `degree - 1` and the integral of `lambda x: x**e` for all rows e of
        the matrix in the domain `[minval[0], maxval[0]) x ... x [minval[-1],
        maxval[-1])`.
    """

    # Setting some values for legibility
    d = len(minval)
    n = degree ** d

    # Vectorized Euclid's Algorithm from base 10 to base `degree`
    e = (jnp.ones(shape = (d, n), dtype = 'int32') * jnp.arange(n, dtype = 'int32')).T // degree**jnp.arange(d) % degree
    # shape: ((d, n) * (n, )).T // (d, ) -> (d, n).T // (d, ) -> (n, d) // (d, ) -> (n, d)

    # Integration of polynomials
    int_basis = jnp.prod((maxval**(e + 1) - minval**(e + 1)) / (e + 1), axis = 1)
    # shape: prod((d, )**(n, d) - (d, )**(n, d), axis = 1) -> prod((n, d), axis = 1) -> (n, )
    return e, int_basis

def Laplace1(f, n):
    return lambda x: jnp.sum(
        jnp.array([D(D(f, i), i)(x) for i in range(n)])
    )

def Laplace2(f, n):
    diag_hess = [D(D(f, i), i) for i in range(n)]
    return lambda x: jnp.sum(
        jnp.array([ddf(x) for ddf in diag_hess])
    )

def Laplace3(f):
    hess_f = jax.jacfwd(jax.grad(f))
    return lambda x: jnp.trace(hess_f(x))

class NN(eqx.Module):
    """
    Custom module.

    Args:
        afun: Callable. Activation function.
        arch: list of integers or 'scalar'.
        key: JAX RNG key for linear layers.
    """
    
    layers: list
    afun: Callable

    def __init__(
        self,
        afun: Callable,
        arch: list[int | Literal['scalar']],
        key: PRNGKeyArray | None = None
    ):
        if key!= None:
            keys = jax.random.split(key, len(arch) - 1)
        else:
            keys = [None] * (len(arch) - 1)

        self.layers = [
            eqx.nn.Linear(
                in_features = arch[i],
                out_features = arch[i + 1],
                key = keys[i]
            ) for i in range(len(arch) - 1)
        ]
        self.afun = afun

    def __call__(self, x: Array):
        for layer in self.layers[:-1]:
            x = self.afun(layer(x))
        return self.layers[-1](x)

    def get_weights(self):
        return [(layer.weight, layer.bias) for layer in self.layers]

def D(f: Callable, i: int) -> Callable:
    """
    Given f:R^n x X ---> R and i natural between 0 and n - 1, D(f, i) returns
    the derivative of f respect to the i-th component

    Args:
        f: function to derive with respect to its i-th compenent. First argument
            must be array with `shape = (n, )` for n > i and the output must
            be scalar.
        i: integer satisfying previous requirement.

    Returns:
        d f / d x_i.
    """
    
    return lambda x, *args, **kargs: jax.grad(
        lambda x, y, z, *args, **kargs: f(
            jnp.concatenate((x, y, z), axis = None),
            *args,
            **kargs
        ),
        argnums = 1
    )(
        x[:i],
        x[i],
        x[i+1:],
        *args,
        **kargs
    )

def MCLS(
    f: Callable,
    basis: list,
    int_basis: Array,
    key: PRNGKeyArray,
    N1: int,
    N2: int = 1,
    minval: Array = jnp.zeros(1),
    maxval: Array = jnp.ones(1)
) -> float:
    
    """
    Evaluates the integral of the function f in the domain `[minval[0], 
    maxval[0]) x ... x [minval[-1], maxval[-1])` using unbias Monte Carlo with 
    Least Square: https://arxiv.org/abs/1806.05492.
    
    Args:
        f: A function to integrate in prod_i [minval[i], maxval[i]).
        basis: A list of `n` linear independent functions.
        int_basis: An array of shape `(n, )` of the integrals of the basis.
        key: A JAX RNG key.
        N1: A positive integer. Number of samples for LS part.
        N2: A positive integer. Number of samples for MC.
        minval: An array or float that is the minima on the cube of integrating.
            Default jnp.zeros(1).
        maxval: An array or float that is the maxima on the cube of integrating.
            Default jnp.ones(1).
    Returns:
        A float estimating the integral of `f` using unbias MCLS.
    """

    # Setting some values for legibility
    n = len(basis)
    d = len(minval)
    key1, key2 = jax.random.split(key, 2)

    # Sampling for least squares
    x = jax.random.uniform(
        key = key1,
        shape = (N1, ) if d == 1 else (N1, d),
        minval = minval,
        maxval = maxval
    )
    del key1

    # Solving least squares
    Q, R = jax.scipy.linalg.qr(
        jnp.array([phi(x) for phi in basis]).T,
        mode = "economic"
    ) # shape: qr((n, N1).T) -> qr((N1, n)) -> (N1, n), (n, n)
    c = jax.scipy.linalg.solve_triangular(R, f(x) @ Q)
    # shape: solve((n, n), (N1, ) @ (N1, n)) -> solve((n, n), (n, )) -> (n, )
    del Q, R

    # Another sample for Monte Carlo
    x = jax.random.uniform(
        key = key2,
        shape = (N2, ) if d == 1 else (N2, d),
        minval = minval,
        maxval = maxval
    )
    del key2
    return c.dot(int_basis) + jnp.mean(f(x) - c.dot(jnp.array(
        [phi(x) for phi in basis]
    )))


def quick_MCLS(
    f: Callable,
    phi: list,
    parameters: ArrayLike,
    int_basis: Array,
    key: PRNGKeyArray,
    N1: int,
    N2: int = 1,
    minval: ArrayLike = jnp.zeros(1),
    maxval: ArrayLike = jnp.ones(1)) -> float:
    
    """
    Evaluates the integral of the function f in the domain `[minval[0], 
    maxval[0]) x ... x [minval[-1], maxval[-1])` using unbias Monte Carlo with 
    Least Square: https://arxiv.org/abs/1806.05492. Identical to `MCLS` if 
    `basis = [lambda x, parameter = parameter: phi(x, parameter) 
             for parameter in parameters]`.
    
    Args:
        f: function to integrate in prod_i [minval[i], maxval[i]).
        phi: function that depends on a parameter such that
            `lambda x: phi(x, parameter) for parameter in parameters` are linear
            independant.
        parameters: parameters for phi. For an array `x` with shape `(N, d)`,
            phi(x, parameters) must return an array with shape 
            `(N, len(parameters))`.
        int_basis: array of shape `(n, )` of the integrals of the basis.
        key: JAX RNG key.
        N1: number of samples for LS part.
        N2: number of samples for MC.
        minval: min value on the cube of integrating.
        maxval: max value on the cube of integrating.

    Returns:
        Integrate estimate of f using unbias MCLS.
    """

    # Setting some values for legibility
    n = len(int_basis)
    d = len(minval)
    key1, key2 = jax.random.split(key, 2)

    # Sampling for least squares
    x = jax.random.uniform(
        key = key1,
        shape = (N1, ) if d == 1 else (N1, d),
        minval = minval,
        maxval = maxval
    )
    del key1

    # Solving least squares
    Q, R = jax.scipy.linalg.qr(
        phi(x, parameters),
        mode = "economic"
    ) # shape: qr((n, N1).T) -> qr((N1, n)) -> (N1, n), (n, n)
    c = jax.scipy.linalg.solve_triangular(R, f(x) @ Q)
    # shape: solve((n, n), (N1, ) @ (N1, n)) -> solve((n, n), (n, )) -> (n, )
    del Q, R

    # Another sample for Monte Carlo
    x = jax.random.uniform(
        key = key2,
        shape = (N2, ) if d == 1 else (N2, d),
        minval = minval,
        maxval = maxval
    )
    del key2
    return c.dot(int_basis) + jnp.mean(f(x) - phi(x, parameters).dot(c))

def arange_base_repr(
    n: int,
    base: int,
    width: int
) -> Array:
    """
    Returns a matrix whose rows are the representation at a given base system of
    all the positive integers up to `n`.

    Args:
        n: Integer, positive. Stop number and number of rows.
        base: Integer base.
        width: Integer, positive. Number of columns of the matrix.

    Returns:
        Integer array matrix with shape `(n, width)`. The returned matrix A
        satisfies `i == jnp.sum(A[i].dot(base**jnp.arange(width)))` for i = 0, 
        ..., n-1.
    """

    # Vectorized Euclid's Algorithm from base 10 to base `base`
    return (jnp.ones(shape = (width, n), dtype = 'int32') 
            * jnp.arange(n, dtype = 'int32')).T // base**jnp.arange(
        width, dtype = 'int32'
    ) % base

def get_polynomial_basis(
    degree: int,
    loc: Array | float = 0.,
    scale: Array | float = 1.,
    minval: ArrayLike = jnp.zeros(1),
    maxval: ArrayLike = jnp.ones(1)
) -> tuple[Callable, Array, Array]:
    """
    Returns a parametrized basis of polynomials, all exponents up to a certain
    degree and its integrals over `[minval[0], maxval[0]) x ... x [minval[-1], 
    maxval[-1])`. The polynomial in question are of the form: `lambda x: 
    jnp.prod(scale*(x - loc)**e, axis=1)` for an exponent parameter `e` where 
    `e < degree`.

    Args:
        degree: positive integer. Supreme norm bound for the exponents of the
            polynomials.
        loc: Float or Array. Roots of all the polynomials.
        scale: Float or Array. Factor for all the polynomials.
        minval: 
    """

    # Setting values for legibility
    d = len(minval)
    n = degree**d

    # Parametrized polynomial basis
    phi = jax.vmap(
        lambda x, e: scale * jnp.prod((x - loc)**e, axis = 1),
        in_axes = (None, 0),
        out_axes = 1
    ) # shape: (N, d), (n, d) -> (N, n)

    # Parameters of the basis
    exp = arange_base_repr(n, degree, d) # shape: (n, d)

    # Integrals of the basis in the domain
    int_basis = scale * jnp.prod(
        ((maxval - loc)**(exp + 1) - (minval - loc)**(exp + 1)) / (exp + 1),
        axis = 1
    )
    # shape: prod((d, )**(n, d) - (d, )**(n, d), axis = 1)
    # -> prod((n, d), axis = 1) -> (n, )
    
    return phi, exp, int_basis

def get_polynomial_basis(
    degree: int,
    loc: Array | float = 0.,
    scale: Array | float = 1.,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> tuple[Callable, Array, Array]:
    """
    Returns a parametrized basis of polynomials, all exponents up to a certain
    degree and its integrals over `[minval[0], maxval[0]) x ... x [minval[-1], 
    maxval[-1])`. The polynomial in question are of the form: `lambda x: 
    jnp.prod(scale*(x - loc)**e, axis=1)` for an exponent parameter `e` where 
    `e < degree`.

    Args:
        degree: positive integer. Supreme norm bound for the exponents of the
            polynomials.
        loc: Float or array, optional. Roots of all the polynomials. Default 0.
        scale: Float or 0 dimentional array, optional. Factor for all the
            polynomials. Default 1.
        minval: An array or float that is the minima on the cube. Default 0.
        maxval: An array or float that is the maxima on the cube. Default 1.
    Returns:
        A polynomial parametrized by its exponent, exponents up to degree
        `degree` and the integrals of all the polynomials over the cube.
    """

    minval, maxval = jnp.array(minval), jnp.array(maxval)
    # d = len(minval) if len(minval.shape) != 0 else 1
    # n = degree**d
    
    if len(minval.shape) == 0:
        # Parametrized polynomial basis
        phi = jax.vmap(
            lambda x, e: scale * (x - loc)**e,
            in_axes = (0, None),
            out_axes = 0
        ) # in_shape: (N, ), (n, ) -> out_shape: (N, n)

        # Parameters of the basis
        exps = jnp.arange(degree)

        # Integrals of the basis over the domain
        int_basis = scale * ((maxval - loc)**(exps + 1) 
                             - (minval - loc)**(exps + 1)) / (exps + 1)
        # shape: (, ) * (((, ) - (, ))**((degree, ) + 1) - ((, ) - (, ))**(
        # (degree, ) + 1)) / ((n, ) + 1) -> (, ) * ((, )**(degree, ) - 
        # (, )**(degree, )) / (degree, ) -> (, ) * ((degree, ) - (degree, )) / 
        # (degree, ) -> (, ) * (degree, ) / (degree, ) -> (, ) * (degree, ) ->
        # (degree, )
        
        return phi, exps, int_basis

    # Parametrized polynomial basis
    phi = jax.vmap(
        lambda x, e: scale * jnp.prod((x - loc)**e, axis = 1),
        in_axes = (None, 0),
        out_axes = 1
    ) # in_shape: (N, d), (n, d) -> out_shape: (N, n)

    # Parameters of the basis
    exps = jnp.array([index for index in np.ndindex(len(minval) * (degree, ))])
    # shape: (n, d)

    # Integrals of the basis over the domain
    int_basis = scale * jnp.prod(
        ((maxval - loc)**(exps + 1) - (minval - loc)**(exps + 1)) / (exps + 1),
        axis = 1
    )
    # shape: (, ) * prod((d, )**(n, d) - (d, )**(n, d), axis = 1) ->
    # (, ) * prod((n, d), axis = 1) -> (n, )
    
    return phi, exps, int_basis

def quick_MCLS(
    f: Callable,
    phi: list,
    parameters: Any,
    int_basis: Array,
    key: PRNGKeyArray,
    N1: int,
    N2: int = 1,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> Array:
    
    """
    Evaluates the integral of the function f in the domain `[minval[0], 
    maxval[0]) x ... x [minval[-1], maxval[-1])` using unbias Monte Carlo with 
    Least Square: https://arxiv.org/abs/1806.05492. Identical to `MCLS` if 
    `basis = [lambda x, parameter = parameter: phi(x, parameter) 
             for parameter in parameters]`.
    
    Args:
        f: A function to integrate over prod_i [minval[i], maxval[i]).
        phi: Function that depends on a parameter such that
            `lambda x: phi(x, parameter) for parameter in parameters` are linear
            independant. Given an array `x` with shape `(N, ) + minval.shape`,
            the evaluation `phi(x, parameters)` must have a shape `(N, 
            len(parameters))`.
        parameters: Parameters of the basis.
        int_basis: An array of shape `(len(parameters), )` of the integrals of 
            the basis.
        key: A JAX RNG key.
        N1: A positive integer. Number of samples for LS part.
        N2: A positive integer. Number of samples for MC. Default 1. For a
            biased estimation, set to 0.
        minval: An array or float that is the minima on the cube of integrating.
            Default 0.
        maxval: An array or float that is the maxima on the cube of integrating.
            Default 1.
    Returns:
        A float estimating the integral of `f` using unbias MCLS.
    """

    # Setting some values for legibility
    minval, maxval = jnp.array(minval), jnp.array(maxval)
    # shape: (, ) or (d1, ..., dk)
    n = len(int_basis)
    shape = minval.shape

    # Sampling for least squares
    x = jax.random.uniform(
        key = key,
        shape = (N1 + N2, ) + shape,
        minval = minval,
        maxval = maxval
    ) # shape: (N1 + N2, ) or (N1 + N2, d1, ..., dk)

    F = f(x)

    # Solving least squares
    Q, R = jax.scipy.linalg.qr(
        phi(x[:N1], parameters),
        mode = "economic"
    ) # shape: qr((N1, n)) -> (N1, n), (n, n)
    c = jax.scipy.linalg.solve_triangular(R, F[:N1] @ Q)
    # shape: solve((n, n), (N1, ) @ (N1, n)) -> solve((n, n), (n, )) -> (n, )
    del Q, R

    return c.dot(int_basis) + jnp.mean(F[N1:] - phi(x[N1:], parameters).dot(c))
    # shape: (n, ).(n, ) + mean((N2, ) - (N2, n).(n, )) -> (, ) + mean((N2, )) 
    # -> (, ) + (, ) -> (, )

def get_samples(
    key: PRNGKeyArray,
    N_i: int,
    N_b: int,
    minval: Array,
    maxval: Array
) -> tuple[Array, Array]:
    """
    Samples over the set and its boundary of arrays with same shape as `minval`
    and `maxval` with entries bounded by the corresponding entries of `minval` 
    and `maxval`. That is, if `minval.shape = (d1, ..., dk)`, it samples over 
    the set of `x` in R^{d1 x ... x dk} such that `minval[i1, ..., ik] <= x[i1, 
    ..., ik] < maxval[i1, ..., ik]` for all posible indices i1, ..., ik.

    Args:
        key: JAX RNG key.
        N_i: A positive integer. Number of samples inside.
        N_b: A positive integer. Number of samples at the boundary.
        minval: An array that gives the lower bounds of the set.
        maxval: An array that gives the upper bounds of the set.
    Returns:
        Two arrays with shapes `(N_i, ) + minval.shape` and `(N_b, ) + 
        minval.shape` respectively.
    """

    # minval.shape = (, ) or (d1, ..., dk)
    shape = minval.shape
    key_i, key_b, key_int1, key_int2 = jax.random.split(key, 4)

    # Sampling in the interior
    x_i = jax.random.uniform(
        key = key_i,
        shape = (N_i, ) + shape,
        minval = minval,
        maxval = maxval
    ) # shape: (N_i, ) or (N_1, d1, ..., dk)

    # Setting what value will take at the border
    max_or_min = jax.random.randint(
        key = key_int1,
        shape = (N_b, ) + shape,
        minval = 0,
        maxval = 2
    ) # shape: (N_b, ) or (N_b, d1, ..., dk)
    max_or_min = minval * max_or_min + maxval * (1 - max_or_min)
    # shape: (, ) * (N_b, ) + (, ) * (N_b, ) -> (N_b, ) + (N_b, ) -> (N_b, ) or
    # (d1, ..., dk) * (N_b, d1, ..., dk) + (d1, ..., dk) * (N_b, d1, ..., dk) ->
    # (N_b, d1, ..., dk) + (N_b, d1, ..., dk) -> (N_b, d1, ..., dk)

    # Sampling at the border
    if len(shape) == 0:
        x_b = max_or_min
        return x_i, x_b
    
    # Sampling first at the interior
    x_b = jax.random.uniform(
        key = key_b,
        shape = (N_b, ) + shape,
        minval = minval,
        maxval = maxval
    ) # shape: (N_b, d1, ..., dk)
    
    # Randomly selecting at what indices x_b will take a value corresponding
    # to the border of the domain
    indices = jnp.c_[
    jnp.arange(N_b),
    jax.random.randint(
        key,
        shape = (N_b, len(shape)),
        minval = 0,
        maxval = jnp.array(shape)
    )
    ].T # shape: c_[(N_b, ), (N_b, k)].T  -> (N_b, k+1).T -> (k+1, N_b)

    # Setting a border value at the indices
    x_b = x_b.at[*indices].set(max_or_min[*indices]) 
    # shape: (N_b, d1, ..., dk)

    return x_i, x_b

def get_boundary_samples(
    key: PRNGKeyArray,
    N: int,
    minval: Array,
    maxval: Array
) -> Array:
    """
    Sample over the boundary of arrays with same shape as `minval`
    and `maxval` with entries bounded by the corresponding entries of `minval` 
    and `maxval`. That is, if `minval.shape = (d1, ..., dk)`, it samples over 
    the set of `x` in R^{d1 x ... x dk} such that `minval[i1, ..., ik] <= x[i1, 
    ..., ik] < maxval[i1, ..., ik]` for all posible indices i1, ..., ik.

    Args:
        key: a PRNG key used as the random key.
        N: integer representing the number of samples.
        minval: minimum (inclusive) value on the set.
        maxval: maximum (exclusive) value on the set.
    Returns:
        A random array at the boundary of the specified set.
    """
    
    # Setting some values for legibility
    shape = minval.shape
    size = minval.size

    # Getting rid of simple case
    if len(shape) == 0:
        return jax.random.randint(key = key, 
                                  shape = (N, ), 
                                  minval = 0, 
                                  maxval = 2) * (maxval - minval) + minval

    # Generating different PRNG keys
    key_sample, key_int1, key_int2 = jax.random.split(key, 3)

    # Sample on the set
    x = jax.random.uniform(
        key_sample,
        shape = (N * size, )
    )

    # Indices on which the sample will take values over the boundary
    indices = size * jnp.arange(N) + jax.random.randint(key_int1, 
                                                        shape = (N, ),
                                                        minval = 0,
                                                        maxval = size)

    # Choosing which value will take, either the minimum (0) or the maxmimum (1)
    minmax = jax.random.randint(
        key_int2,
        shape = (N, ),
        minval = 0,
        maxval = 2
    )

    # Replacing random indices by its extremum
    x = x.at[indices].set(minmax).reshape((N, ) + shape)

    # Rescaling
    return x * (maxval - minval) + minval

def train(
    number_batch = 5_000,
    number_mc_samples = 501,
    polynomial_degree = 50,
    loc = 0.,
    scale = 1.,
    MC_MCLS_split = 500,
    aimed_function = lambda x: jnp.prod(jnp.cos(jnp.pi * x), axis = 1),
    in_size = 3,
    out_size = 'scalar',
    width = 50,
    depth = 3,
    activation = jnp.tanh,
    minval = jnp.zeros(3),
    maxval = jnp.ones(3),
    seed = 0,
    learning_rate = 1e-3,
    use_MCLS = True
):
    key, key_model = jax.random.split(jax.random.key(seed))
    d = len(minval)

    model = eqx.nn.MLP(
        in_size = in_size,
        out_size = out_size,
        width_size = width,
        depth = depth,
        activation = activation,
        key = key
    )
    
    if use_MCLS:
        phi, exps, int_basis = get_polynomial_basis(
            polynomial_degree,
            loc,
            scale,
            minval,
            maxval
        )

    @eqx.filter_value_and_grad
    def compute_loss_MC(model, x, y):
        pred_y = jax.vmap(model)(x)
        return jnp.mean((pred_y - y)**2)

    @eqx.filter_value_and_grad
    def compute_loss_MCLS(model, x, y, phi, exps, int_basis, N):
        pred_y = jax.vmap(rev_Laplace(model))(x)
        F = (pred_y - y)**2
        Q, R = jax.scipy.linalg.qr(
            phi(x[:N], exps),
            mode = "economic"
        )
        c = jax.scipy.linalg.solve_triangular(R, F[:N] @ Q)
        return c.dot(int_basis) + jnp.mean(F[N:] - phi(x[N:], exps).dot(c))

    if use_MCLS:
        compute_loss = lambda model, x, y: compute_loss_MCLS(
            model,
            x,
            y,
            phi,
            exps, 
            int_basis,
            MC_MCLS_split
        )
    else:
        compute_loss = compute_loss_MC

    @eqx.filter_jit
    def make_step(model, x, y, opt_state):
        loss, grads = compute_loss(model, x, y)
        updates, opt_state = optimazer.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return loss, model, opt_state

    optimazer = optax.adam(learning_rate)
    opt_state = optimazer.init(eqx.filter(model, eqx.is_inexact_array))

    for step in range(number_batch):
        x = jax.random.uniform(
            key = key,
            shape = (number_mc_samples, ) if d == 1 else (number_mc_samples, d),
            minval = minval,
            maxval = maxval
        )
        y = aimed_function(x)
        loss, model, opt_state = make_step(model, x, y, opt_state)
        loss = loss.item()
        if step % 100 == 0:
            print(f"step: {step}, loss: {loss}")
        key, = jax.random.split(key, 1)

    print(f"step: {number_batch - 1}, loss: {loss}")
    print(f"accuray: {accuracy_test(lambda x: -jnp.prod(jnp.cos(x), axis = 1) / 3,jax.vmap(model), key, minval, maxval)}")
    return model

@jax.jit
def _LegendreCoef2(k):
    # k = jnp.arange(n, dtype = 'float32') # shape: (n, )
    n = k[:, None] # shape: (n, 1)
    
    sign = (-1)**(n % 4 == (k+2) % 4).astype('int32')
    
    return jax.lax.exp(
        jax.lax.lgamma((n+k+1)*.5)
        -(jax.lax.lgamma(k+1)
          +jax.lax.lgamma(n-k+1)
          +jax.lax.lgamma((k-n+1)*.5))
    ) * 2**n * sign

def LegendreCoef2(n):
    """
    Coefficients of all Legendre polynomials up to degree `n`.

    Args:
        n: positive integer, upper bound on the degree of the Legendre
        polynomials

    Returns:
        Matrix whose `i`-th row is a list of coefficients of the `i`-th Legendre
        polynomial

    Note:
        Less precise results than LegendreCoef in general but faster.
    """
    
    return _LegendreCoef2(jnp.arange(n, dtype = 'float32'))

def LegendreCoef(N: int):
    """
    Coefficients of the first N even and odd Legendre polynomials.

    Args:
        N: positive integer, number of even and odd Legendre poplynomials.

    Returns:
        Matrix array where the `i`-th row correspondes to the coefficients of 
        the `i`-th Legendre polynomial. The `j`-th column corresponds to the
        coefficient of `x**j`.
    """

    # Setting some values for later
    dim = 2*N
    k = jnp.arange(dim)
    a = jnp.zeros((2, dim))
    a = a.at[k[:2], k[:2]].set(jnp.ones(2))
    if N == 1:
        return a

    def body(carry, _):
        n, n_flat, y = carry
        # n.shape = (2, 1)
        # n_flat.shape = (2, )
        # y.shape = (2, dim)

        y = (n+k-1) / (k-n) * y
        # shape: ((2, 1) + (dim, ) - 1) / ((dim, ) - (2, 1)) * (2, dim) -> 
        # (2, dim) / (2, dim) * (2, dim) -> (2, dim)
        
        y = y.at[k[:2], n_flat].set(
            ((2-4 * n_flat) / (n_flat * (n_flat-1))) * y[k[:2], n_flat-2]
        )
        # shape: (2 - 4 * (2, )) / ((2, ) - ((2, ) - 1)) * (2, ) ->
        # (2, ) / (2, ) * (2, ) -> (2, )

        return (n+2, n_flat+2, y), y

    n = k[2:4, None]
    n_flat = n[:, 0]
    init = (n, n_flat, a)

    _, y = jax.lax.scan(body, init, length = N-1)
    y = y.reshape((dim-2, dim))

    return jnp.r_[a, y]

def get_polynomial_basis0(
    degree: int,
    loc: Array | float = 0.,
    scale: Array | float = 1.,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> tuple[Callable, Array]:
    """
    Returns a basis of all polynomials with degree up to `degree` and its 
    integrals over `[minval[0], maxval[0]) x ... x [minval[-1], maxval[-1])`.

    Args:
        degree: positive integer. Supreme norm bound for the exponents of the
            polynomials.
        loc: float or array, optional. Roots of all the polynomials. Default 0.
        scale: Float or 0 dimentional array, optional. Factor for all the
            polynomials. Default 1.
        minval: an array or float that is the minima on the cube. Default 0.
        maxval: an array or float that is the maxima on the cube. Default 1.

    Returns:
        A function that returns the basis value at the input array and an array
        of basis' integrals.
    """

    minval, maxval = jnp.array(minval), jnp.array(maxval)
    # d = len(minval) if len(minval.shape) != 0 else 1
    # n = degree**d
    
    if len(minval.shape) == 0:
        # Exponents for all the basis
        exps = jnp.arange(degree)
        # shape: (n, )
        
        # Polynomial basis
        phi = jax.vmap(lambda x: scale * (x - loc)**exps)
        # in.shape: (N, ) -> out.shape: (N, n)

        # Integrals of the basis over the domain
        int_basis = scale * ((maxval - loc)**(exps + 1) 
                             - (minval - loc)**(exps + 1)) / (exps + 1)
        # shape: (, ) * (((, ) - (, ))**((n, ) + 1) - ((, ) - (, ))**((n, ))) /
        # ((n, ) + 1) -> ((n, ) - (n, )) / (n, ) -> (n, )
        
        return phi, int_basis

    # Exponents for all the basis
    exps = jnp.array([index for index in np.ndindex(len(minval) * (degree, ))])
    # shape: (n, d)
    
    # Parametrized polynomial basis
    phi = jax.vmap(lambda x: jnp.prod(scale * (x - loc)**exps, axis = 1))
    # in.shape: (N, d) -> out.shape: (N, n)

    # Integrals of the basis over the domain
    int_basis = scale * jnp.prod(
        ((maxval - loc)**(exps + 1) - (minval - loc)**(exps + 1)) / (exps + 1),
        axis = 1
    )
    # shape: (, ) * prod((d, )**(n, d) - (d, )**(n, d), axis = 1) ->
    # (, ) * prod((n, d), axis = 1) -> (n, )
    
    return phi, int_basis

def get_polynomial_basis1(
    degree: int,
    loc: Array | float = 0.,
    scale: Array | float = 1.,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> tuple[Callable, Array]:
    """
    Returns a basis of all polynomials with degree up to `degree` and its 
    crossed integrals over `[minval[0], maxval[0]) x ... x [minval[-1], 
    maxval[-1])`.

    Args:
        degree: positive integer. Supreme norm bound for the exponents of the
            polynomials.
        loc: float or array, optional. Roots of all the polynomials. Default 0.
        scale: Float or 0 dimentional array, optional. Factor for all the
            polynomials. Default 1.
        minval: an array or float that is the minima on the cube. Default 0.
        maxval: an array or float that is the maxima on the cube. Default 1.

    Returns:
        A function that returns the basis value at the input array and a
        matrix array whose entries are the integral of its product on the
        specified domain.
    """

    minval, maxval = jnp.array(minval), jnp.array(maxval)
    # d = len(minval) if len(minval.shape) != 0 else 1
    # n = degree**d
    
    if len(minval.shape) == 0:
        # Exponents for all the basis
        exps = jnp.arange(degree)
        # shape: (n, )
        
        # Polynomial basis
        phi = jax.vmap(lambda x: scale * (x - loc)**exps)
        # in.shape: (N, ) -> out.shape: (N, n)

        # Integrals of the product of the basis over the domain
        E = exps[:, None] + exps + 1
        # shape: (n, 1) + (n, ) + (, ) -> (n, n)
        int_basis = scale * ((maxval - loc)**E
                              - (minval - loc)**E) / E
        # shape: (, ) * (((, ) - (, ))**(n, n) - ((, ) - (,))**(n, n)) / (n, n)
        # -> ((n, n) - (n, n)) / (n, n) -> (n, n)
        
        return phi, int_basis

    # Exponents for all the basis
    exps = jnp.array([index for index in np.ndindex(len(minval) * (degree, ))])
    # shape: (n, d)
    
    # Parametrized polynomial basis
    phi = jax.vmap(lambda x: jnp.prod(scale * (x - loc)**exps, axis = 1))
    # in.shape: (N, d) -> out.shape: (N, n)

    # Integrals of the product of the basis over the domain
    E = exps[:, None, :] + exps + 1
    # shape: (n, n, d)
    int_basis = scale * jnp.prod(
        ((maxval - loc)**E - (minval - loc)**E) / E,
        axis = -1
    )
    # shape: (, ) * prod(((d, )**(n, n, d) - (d, )**(n, n, d)) / (n, n, d), 
    # axis = -1) -> prod(((n, n, d) - (n, n, d)) / (n, n, d), axis = -1) ->
    # prod((n, n, d), axis = - 1) -> (n, n)
    
    return phi, int_basis

def get_Legendre_basis(degree: int, dim: int):
    """
    Returns the multidimensional Legendre polynomial basis as a function.

    Args:
        degree: positive integer. Supreme norm bound for the exponents of the
            polynomials.
        dim: positive integer. Dimension input of the Legendre polynomials.

    Returns:
        A function that returns the basis value at the input array. 
    """
    vLegendre = jax.vmap(jax.vmap(partial(Legendre, degree)))
    # in.shape: (N, dim) -> out.shape: (N, dim, degree)

    # Dummy variable as an input example for partial_einsum
    A = jnp.zeros(shape = (dim, degree))
    
    einsum_input = [A[i//2] if i%2 == 0 else [i//2]
                    for i in range(2*dim)] + [range(dim)]

    # partial_einsum avoids creating the previous input for each matrix A as
    # well as allowing to vectorize the desired Einstein summation.
    fix_einsum = partial_einsum(*einsum_input)
    # in.shape: (dim, degree) -> out.shape: dim*(degree, )
    
    vfix_einsum = jax.vmap(lambda x: fix_einsum(x).flatten())
    # in.shape: (N, dim, degree) -> out.shape: (N, degree**dim)
    
    return jax.jit(lambda x: vfix_einsum(vLegendre(x)))

def train(
    model = make_MLP(),
    number_steps: int = 5_000,
    interior_samples: int = 2_000,
    boundary_samples: int = 1_000,
    true_Laplacian: Callable = f,
    true_boundary: Callable = g,
    minval: Array | float = -jnp.ones(d),
    maxval: Array | float =  jnp.ones(d),
    seed: int = 0,
    learning_rate: float = 1e-3,
    degree: int = 10,
    MC_MCLS_split: int = 1
):
    key = jax.random.key(seed)
    minval, maxval = jnp.array(minval), jnp.array(maxval)
    d = len(minval) if len(minval.shape) != 0 else 'scalar' 

    jit_sampling = jax.jit(
        partial(
            get_samples,
            N_i = interior_samples,
            N_b = boundary_samples,
            minval = minval,
            maxval = maxval
        )
    )

    basis, int_basis = get_Legendre_basis(degree, d, integral_order=2)

    @eqx.filter_value_and_grad
    def compute_loss(
        model: Callable,
        x_i: Array,
        x_b: Array,
        y_i: Array,
        y_b: Array,
        basis: Callable = basis,
        int_basis: Array = int_basis,
        N: int = MC_MCLS_split
    ) -> Array:
        z_i = jax.vmap(rev_Laplace(model))(x_i)
        F = z_i - y_i
        
        Q, R = jax.scipy.linalg.qr(
            basis(x_i[N:]),
            mode = "economic"
        )
        c = jax.scipy.linalg.solve_triangular(R, F[N:] @ Q)

        loss_i = jnp.mean(
            (F[:N] - basis(x_i[:N]).dot(c))**2
        ) * int_basis[0, 0] + jnp.einsum('ii,i', int_basis, c**2)

        z_b = jax.vmap(model)(x_b)
        loss_b = jnp.mean((z_b - y_b)**2)
        
        return loss_i + loss_b

    @eqx.filter_jit
    def make_step(
        model: Callable, 
        x_i: Array,
        x_b: Array,
        y_i: Array,
        y_b: Array,
        opt_state
    ):
        loss, grads = compute_loss(model, x_i, x_b, y_i, y_b)
        updates, opt_state = optimazer.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return loss, model, opt_state

    optimazer = optax.adam(learning_rate)
    opt_state = optimazer.init(eqx.filter(model, eqx.is_inexact_array))
    training_data = np.zeros((number_steps, ))

    for step in range(1, number_steps + 1):
        x_i, x_b = jit_sampling(key)
        y_i = true_Laplacian(x_i)
        y_b = true_boundary(x_b)
        loss, model, opt_state = make_step(model, x_i, x_b, y_i, y_b, opt_state)
        loss = loss.item()
        training_data[step - 1] = loss
        if step % 100 == 0:
            print(f"step: {step}, loss: {loss}")
        key, = jax.random.split(key, 1)

    return model, training_data

basis, int_basis = get_Legendre_basis(degree, d, integral_order=2)
def MCLS_MC_loss(
    model: Callable,
    x: tuple[Array, Array],
    y: tuple[Array, Array],
    basis: Callable = basis,
    int_basis: Array = int_basis,
    N: int = MC_MCLS_split
) -> Array:
    x_i, x_b = x
    y_
    z_i = jax.vmap(rev_Laplace(model))(x_i)
    F = z_i - y_i # function to integrate its square
    
    Q, R = jax.scipy.linalg.qr(
        basis(x_i[N:]),
        mode = "economic"
    )
    c = jax.scipy.linalg.solve_triangular(R, F[N:] @ Q)

    loss_i = jnp.mean(
        (F[:N] - basis(x_i[:N]).dot(c))**2
    ) * int_basis[0, 0] + jnp.einsum('ii,i', int_basis, c**2)

    z_b = jax.vmap(model)(x_b)
    loss_b = jnp.mean((z_b - y_b)**2)
    
    return loss_i + loss_b

@partial(jax.jit, static_argnums = [1, 2, 3, 4, 5, 6])
def get_data(
    key: PRNGKeyArray,
    interior_samples: int = 2_000,
    boundary_samples: int = 1_000,
    minval: Array | float = -jnp.ones(d),
    maxval: Array | float =  jnp.ones(d),
    true_Laplacian: Callable = f,
    true_boundary: Callable = g
) -> tuple[Array, Array]:
    x = get_samples(
        key,
        interior_samples,
        boundary_samples,
        minval,
        maxval
    )
    y = true_Laplacian(x[0]), true_boundary(x[1])
    return x, y

def train(
    number_steps: int = 5_000,
    interior_samples: int = 2_000,
    boundary_samples: int = 2_000,
    true_Laplacian: Callable = f,
    true_boundary: Callable = g,
    minval: Array | float = -jnp.ones(d),
    maxval: Array | float = jnp.ones(d),
    MLP_width: int = 100,
    MLP_depth: int = 3,
    MLP_act: Callable = jnp.tanh,
    seed: int = 0,
    learning_rate: float = 1e-3,
    use_MCLS_interior: bool = True,
    use_MCLS_boundary: bool = False,
    polynomial_degree: int = 10,
    loc: Array | float = 0.,
    scale: float = 1.,
    MC_MCLS_split: int = 1,
    test = False
):
    key, key_model = jax.random.split(jax.random.key(seed))
    minval, maxval = jnp.array(minval), jnp.array(maxval)
    d = len(minval) if len(minval.shape) != 0 else 'scalar' 

    model = eqx.nn.MLP(
        in_size = d,
        out_size = 'scalar',
        width_size = MLP_width,
        depth = MLP_depth,
        activation = MLP_act,
        key = key_model
    )
    
    if test:
        phi, int_basis = get_polynomial_basis2(
            polynomial_degree,
            loc,
            scale,
            minval,
            maxval
        )

        @eqx.filter_value_and_grad
        def compute_loss(
            model: Callable, 
            x_i: Array,
            x_b: Array,
            y_i: Array,
            y_b: Array,
            phi: Callable = phi, 
            int_basis: Array = int_basis, 
            N: int = MC_MCLS_split
        ) -> Array:
            
            z_i = jax.vmap(rev_Laplace(model))(x_i)
            F = z_i - y_i
            
            Q, R = jax.scipy.linalg.qr(
                phi(x_i[N:]),
                mode = "economic"
            )
            c = jax.scipy.linalg.solve_triangular(R, F[N:] @ Q)

            loss_i = jnp.mean(
                (F[:N] - phi(x_i[:N]).dot(c))**2
            ) * int_basis[0, 0] + jnp.einsum(c, [0], int_basis, [0, 1], c, [1])

            z_b = jax.vmap(model)(x_b)
            loss_b = jnp.mean((z_b - y_b)**2)
            
            return loss_i + loss_b

    elif use_MCLS_interior or use_MCLS_boundary:
        phi, int_basis = get_polynomial_basis(
            polynomial_degree,
            loc,
            scale,
            minval,
            maxval
        )

        if not use_MCLS_boundary:
            @eqx.filter_value_and_grad
            def compute_loss(
                model: Callable, 
                x_i: Array,
                x_b: Array,
                y_i: Array,
                y_b: Array,
                phi: Callable = phi, 
                int_basis: Array = int_basis, 
                N: int = MC_MCLS_split
            ) -> Array:
                
                z_i = jax.vmap(rev_Laplace(model))(x_i)
                F = (z_i - y_i)**2
                
                Q, R = jax.scipy.linalg.qr(
                    phi(x_i[N:]),
                    mode = "economic"
                )
                c = jax.scipy.linalg.solve_triangular(R, F[N:] @ Q)
    
                loss_i = jnp.mean(
                    F[:N] - phi(x_i[:N]).dot(c)
                ) * int_basis[0] + c.dot(int_basis)
    
                z_b = jax.vmap(model)(x_b)
                loss_b = jnp.mean((z_b - y_b)**2)
                
                return loss_i + loss_b

        elif not use_MCLS_interior:
            @eqx.filter_value_and_grad
            def compute_loss(
                model: Callable, 
                x_i: Array,
                x_b: Array,
                y_i: Array,
                y_b: Array,
                phi: Callable = phi, 
                int_basis: Array = int_basis, 
                N: int = MC_MCLS_split
            ) -> Array:
                
                z_i = jax.vmap(rev_Laplace(model))(x_i)
                loss_i = jnp.mean((z_i - y_i)**2)
    
                z_b = jax.vmap(model)(x_b)
                F = (z_b - y_b)**2
    
                Q, R = jax.scipy.linalg.qr(
                    phi(x_b[N:]),
                    mode = "economic"
                )
                c = jax.scipy.linalg.solve_triangular(R, F[N:] @ Q)
                
                loss_b = jnp.mean(
                    F[:N] - phi(x_b[:N]).dot(c)
                ) * int_basis[0] + c.dot(int_basis)
                
                return loss_i + loss_b

        else:
            @eqx.filter_value_and_grad
            def compute_loss(
                model: Callable, 
                x_i: Array,
                x_b: Array,
                y_i: Array,
                y_b: Array,
                phi: Callable = phi, 
                int_basis: Array = int_basis, 
                N: int = MC_MCLS_split
            ) -> Array:
                
                z_i = jax.vmap(rev_Laplace(model))(x_i)
                F = (z_i - y_i)**2
                
                Q, R = jax.scipy.linalg.qr(
                    phi(x_i[N:]),
                    mode = "economic"
                )
                c = jax.scipy.linalg.solve_triangular(R, F[N:] @ Q)
    
                loss_i = jnp.mean(
                    F[:N] - phi(x_i[:N]).dot(c)
                ) * int_basis[0] + c.dot(int_basis)
    
                z_b = jax.vmap(model)(x_b)
                F = (z_b - y_b)**2
    
                Q, R = jax.scipy.linalg.qr(
                    phi(x_b[N:]),
                    mode = "economic"
                )
                c = jax.scipy.linalg.solve_triangular(R, F[N:] @ Q)
                
                loss_b = jnp.mean(
                    F[:N] - phi(x_b[:N]).dot(c)
                ) * int_basis[0] + c.dot(int_basis)
                
                return loss_i + loss_b

    else:
        @eqx.filter_value_and_grad
        def compute_loss(
            model: Callable,
            x_i: Array,
            x_b: Array,
            y_i: Array,
            y_b: Array
        ) -> Array:
            
            z_i = jax.vmap(rev_Laplace(model))(x_i)
            loss_i = jnp.mean((z_i - y_i)**2)
            
            z_b = jax.vmap(model)(x_b)
            loss_b = jnp.mean((z_b - y_b)**2)
            
            return loss_i + loss_b

    @eqx.filter_jit
    def make_step(
        model: Callable, 
        x_i: Array,
        x_b: Array,
        y_i: Array,
        y_b: Array,
        opt_state
    ):
        loss, grads = compute_loss(model, x_i, x_b, y_i, y_b)
        updates, opt_state = optimazer.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return loss, model, opt_state

    optimazer = optax.adam(learning_rate)
    opt_state = optimazer.init(eqx.filter(model, eqx.is_inexact_array))
    training_data = np.zeros((number_steps, 3))
    ml_model = model
    mal_model = model
    minimum_loss = jnp.inf
    minimum_abs_loss = jnp.inf

    for step in range(1, number_steps + 1):
        x_i, x_b = get_samples(
            key,
            interior_samples,
            boundary_samples,
            minval,
            maxval
        )
        y_i = true_Laplacian(x_i)
        y_b = true_boundary(x_b)
        loss, model, opt_state = make_step(model, x_i, x_b, y_i, y_b, opt_state)
        loss = loss.item()
        if minimum_loss > loss:
            minimum_loss = loss
            ml_model = model
        if np.abs(minimum_abs_loss) > np.abs(loss):
            minimum_abs_loss = loss
            mal_model = model
        training_data[step - 1] = np.array([loss,
                                            minimum_loss,
                                            minimum_abs_loss])
        if step % 100 == 0:
            print(f"step: {step}, loss: {loss}")
        key, = jax.random.split(key, 1)

    return model, ml_model, mal_model, training_data

def partial_einsum(
    subscripts, /,
    *operands,
    out: None = None,
    optimize: str | bool | list[tuple[int, ...]] = "optimal",
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
    _dot_general: Callable[..., Array] = jax.lax.dot_general,
    out_type=None,
) -> Callable:
    """Partial Einstein summation

    Implementation of :func:`jax.numpy.einsum` but changing input and output
    formats.

    Given an input example, returns a function that performs the asked einsum
    for all list of compatible arrays.

    Args:
        subscripts: string containing axes names separated by commas.
        *operands: sequence of one or more arrays corresponding to the 
            subscripts.
        optimize: specify how to optimize the order of computation. In JAX this
            defaults to ``"optimal"`` which produces optimized expressions via
            the opt_einsum_ package. Other options are ``True`` (same as 
            ``"optimal"``), ``False`` (unoptimized), or any string supported by
            ``opt_einsum``, which includes ``"auto"``, ``"greedy"``,
            ``"eager"``, and others. It may also be a pre-computed path (see
            :func:`~jax.numpy.einsum_path`).
        precision: either ``None`` (default), which means the default precision
            for the backend, a :class:`~jax.lax.Precision` enum value
            (``Precision.DEFAULT``, ``Precision.HIGH`` or
            ``Precision.HIGHEST``).
        preferred_element_type: either ``None`` (default), which means the
            default accumulation type for the input types, or a datatype,
            indicating to accumulate results to and return a result with that
            datatype.
        out: unsupported by JAX
        _dot_general: optionally override the ``dot_general`` callable used by
            ``einsum``. This parameter is experimental, and may be removed
            without warning at any time.

    Returns:
        Functions that performs the asked einsum for all compatible arrays.

    Examples:
        >>> x = jnp.arange(4)
        >>> y = jnp.array([5, 4, 3, 2])
        >>> z = jnp.ones(16)
        >>> fix_einsum0 = partial_einsum('i,i', x, x)
        >>> fix_einsum1 = partial_einsum(x, [0], x, [0])
        >>> fix_einsum0([x, x]), jnp.einsum('i,i', x, x)
        (Array(14, dtype=int32), Array(14, dtype=int32))
        >>> fix_einsum1([x, x]), jnp.einsum(x, [0], x, [0])
        (Array(14, dtype=int32), Array(14, dtype=int32))
        >>> fix_einsum0([x, y]), jnp.einsum('i,i', x, y)
        (Array(16, dtype=int32), Array(16, dtype=int32))
        >>> fix_einsum0([z, z])
        Array(16, dtype=int32)

    Notes:
        This function is a copy paste of jnp.einsum for JAX version 0.4.38 with
        minor modifications. Incompatibilities with future or past JAX versions
        may occur.
    """
    src = jax._src.numpy.lax_numpy
    operands = (subscripts, *operands)
    if out is not None:
        raise NotImplementedError("The 'out' argument to jnp.einsum is not"
                                 "supported.")
    spec = operands[0] if isinstance(operands[0], str) else None
    path_type = 'optimal' if optimize is True else (
        src.Unoptimized() if optimize is False else optimize)

    # Allow handling of shape polymorphism
    non_constant_dim_types = {
        type(d) for op in operands if not isinstance(op, str)
        for d in np.shape(op) if not jax.core.is_constant_dim(d)
    }
    if not non_constant_dim_types:
        contract_path = opt_einsum.contract_path
    else:
        ty = next(iter(non_constant_dim_types))
        contract_path = src._poly_einsum_handlers.get(
            ty, src._default_poly_einsum_handler
        )
    # using einsum_call=True here is an internal api for opt_einsum... sorry
    _, contractions = contract_path(
        *operands, einsum_call=True, use_blas=True, optimize=path_type)

    contractions = tuple((a, frozenset(b), c) for a, b, c, *_ in contractions)

    einsum = jax.jit(src._einsum, static_argnums=(1, 2, 3, 4, 5), inline=True)
    if spec is not None:
        einsum = jax.named_call(einsum, name=spec)
    return partial(einsum, contractions=contractions, precision=precision,
                  preferred_element_type=preferred_element_type,
                   _dot_general=_dot_general, out_type=out_type)

def get_Legendre_basis(
    degree: int,
    dim: int,
    integral_order: 0 | 1 | 2 = 1
) -> tuple[Callable, Array | None]:
    r"""
    Returns the multidimensional Legendre polynomial basis as a function and its
    integrals over the set
    
    .. math::
        \{x \in \mathbb{R}^dim: -1 \leq x < 1}

    Args:
        degree: positive integer. Supreme norm bound for the exponents of the
            polynomials.
        dim: positive integer. Dimension input of the Legendre polynomials.

    Returns:
        A function that returns the basis value at the input array. 
    """
    vLegendre = jax.vmap(jax.vmap(partial(Legendre, degree)))
    # in.shape: (N, dim) -> out.shape: (N, dim, degree)

    # Dummy variable as an input example for partial_einsum
    A = jnp.zeros(shape = (dim, degree))
    
    einsum_input = [A[i//2] if i%2 == 0 else [i//2]
                    for i in range(2*dim)] + [range(dim)]

    # partial_einsum avoids creating the previous input for each matrix A as
    # well as allowing to vectorize the desired Einstein summation.
    fix_einsum = partial_einsum(*einsum_input)
    # in.shape: (dim, degree) -> out.shape: dim*(degree, )
    
    vfix_einsum = jax.vmap(lambda x: fix_einsum(x).flatten())
    # in.shape: (N, dim, degree) -> out.shape: (N, degree**dim)

    phi = jax.jit(lambda x: vfix_einsum(vLegendre(x)))

    if integral_order == 0:
        return phi, None

    if integral_order == 1:
        int_basis = jnp.zeros(degree**dim).at[0].set(2.)
        return phi, int_basis

    idx = jnp.array([index for index in np.ndindex(dim * (degree, ))])
    int_basis = jnp.diag(jnp.prod(2 / (idx + 1), axis=-1))

    return phi, int_basis

def LSMC_sample0(
    key: PRNGKeyArray,
    N: int,
    d: int,
    minval: Array | float = 0.,
    maxval: Array | float = 1.,
    sampling: str = 'RS',
    indices: Array = None,
    basis: Callable = MultiLegendreP
) -> Array:
    if indices is None:
        degree = jnp.floor(jnp.power(N/10, 1/d)).astype('int32')
        indices = jnp.mgrid[*(d*(slice(0, degree), ))].reshape((d, degree**d)).T
        basis = MultiLegendreP
    n = len(indices)
    ckey, skey = jax.random.split(key)
    k = int(N/n)+1
    
    match sampling:
        case 'RS':
            def scan_body(carry, index):
                ukey, xkey, wkey, skey = jax.random.split(carry, 4)
                x = jax.random.uniform(xkey, (k, d),
                                       minval=minval, maxval=maxval)
                u = jax.random.uniform(ukey, (k, ))
                idx = u < basis(index, x)**2
            
                cond_fun = lambda val: jnp.logical_not(jnp.all(val[1]))
                
                def while_body(val):
                    x, idx, wkey = val
                    ukey, xkey, wkey = jax.random.split(wkey, 3)
                    x = jnp.where(
                        idx[..., None],
                        x,
                        jax.random.uniform(xkey, (k, d),
                                           minval=minval, maxval=maxval)
                    )
                    u = jnp.where(
                        idx,
                        -1,
                        jax.random.uniform(ukey, (k, ))
                    )
                    idx = u < basis(index, x)**2
                    return x, idx, wkey
            
                init_val = (x, idx, wkey)
                x, _, _ = jax.lax.while_loop(cond_fun, while_body, init_val)
                
                return skey, x

        case 'IS':
            def scan_body(carry, index):
                ukey, dkey, skey = jax.random.split(carry, 3)
                x = jax.random.uniform(ukey, shape=(2*k, d),
                                       minval=minval, maxval=maxval)
                w = basis(index, x)**2
                return skey, jax.random.choice(dkey, x, (k, ), p=w)

        case _:
            raise NotImplementedError("Only rejection sampling (RS) and "
                                      "importance sampling (IS) supported.")

    init = skey
    _, x = jax.lax.scan(scan_body, init, indices)
    return x.reshape((k*n, d))

def get_polynomial_basis(
    degree: int,
    integral_order: 0 | 1 | 2 = 1,
    loc: Array | float = 0.,
    scale: Array | float = 1.,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> tuple[Callable, Array | None]:
    r"""
    Returns a basis of all polynomials with degree up to `degree` and its 
    integrals over the set

    .. math::

        \{x: \mathrm{minval} \leq x < \mathrm{maxval} \}

    Args:
        degree: nonnegative integer. Supreme norm bound for the exponents of the
            polynomials.
        integral_order: 0, 1 or 2. If 0, second output is set to `None`. If 1,
            second output is an array with shape `(degree, )` of the integrals
            of the basis over the specified cube. If 2, second output is an
            array with shape `(degree, degree)` of the crossed integrals of the
            basis over the specified cube.
        loc: float or array, optional. Roots of all the polynomials. Default 0.
        scale: Float or 0 dimentional array, optional. Factor for all the
            polynomials. Default 1.
        minval: an array or float that is the minima on the cube. Default 0.
        maxval: an array or float that is the maxima on the cube. Default 1.

    Returns:
        A function that returns the basis value at the input array and an array
        of basis' integrals.
    """

    minval, maxval = jnp.array(minval), jnp.array(maxval)
    # d = len(minval) if len(minval.shape) != 0 else 1
    # n = degree**d

    if len(minval.shape) == 0:
        # Exponents for all the basis
        exps = jnp.arange(degree)
        # shape: (n, )

        # Polynomial basis
        phi = jax.vmap(lambda x: scale * (x - loc)**exps)
        # in.shape: (N, ) -> out.shape: (N, n)

        if integral_order == 0:
            return phi, None
    
        if integral_order == 1:
            # Integrals of the basis over the domain
            int_basis = scale * ((maxval - loc)**(exps + 1) 
                                 - (minval - loc)**(exps + 1)) / (exps + 1)

            return phi, int_basis

        # Integrals of the product of the basis over the domain
        E = exps[:, None] + exps + 1
        # shape: (n, 1) + (n, ) + (, ) -> (n, n)

        int_basis = scale * ((maxval - loc)**E
                              - (minval - loc)**E) / E

        return phi, int_basis

    # Exponents for all the basis
    exps = jnp.array([index for index in np.ndindex(len(minval) * (degree, ))])
    # shape: (n, d)

    # Parametrized polynomial basis
    phi = jax.vmap(lambda x: jnp.prod(scale * (x - loc)**exps, axis = 1))
    # in.shape: (N, d) -> out.shape: (N, n)

    if integral_order == 0:
        return phi, None

    if integral_order == 1:
        # Integrals of the basis over the domain

        int_basis = scale * jnp.prod(
            ((maxval - loc)**(exps + 1)
             - (minval - loc)**(exps + 1)) / (exps + 1),
            axis = 1
        )
        return phi, int_basis

    # Integrals of the product of the basis over the domain

    E = exps[:, None, :] + exps + 1
    # shape: (n, n, d)
    int_basis = scale * jnp.prod(
        ((maxval - loc)**E - (minval - loc)**E) / E,
        axis = -1
    )
    
    return phi, int_basis

def randintsum(key, n, N):
    x = jax.random.uniform(key, (N, 1))
    a = jnp.arange(n)
    return jnp.sum(jnp.logical_and(a/n <= x, x < (a+1)/n), axis=0)

def rejection_sampling(
    key: PRNGKeyArray,
    pdf: Callable,
    maxpdf: float = 1.,
    shape: tuple[int, ...] | int = (),
    minval: Array | float = 0.,
    maxval: Array | float = 1.
):
    """Rejection Sampling
    Samples over a distribution given by its (normalized) probability density
    function.

    Args:
        key: a PRNG key used as the random key.
        pdf: probability distribution function. Expected signature `def
            pdf(x: Array) -> Array` where its input can have shape `shape`.
        maxpdf: float. Maximum value of `pdf`.
        shape: tuple of positive integers or positive integer. Shape of the
            sample
        minval: optional, a minimum (inclusive) value broadcast-compatible with
            shape for the range (default 0).
        maxval: optional, a maximum (exclusive) value broadcast-compatible with
            shape for the range (default 1).

    Returns:
        An array of shape `shape` sampled from the desired distribution.
    """

    
    n = shape if isinstance(shape, int) else shape[:1]
    ukey, xkey, wkey = jax.random.split(key, 3)
    x = jax.random.uniform(xkey, shape, minval=minval, maxval=maxval)
    u = jax.random.uniform(ukey, n, maxval=maxpdf)
    axis = jnp.arange(1, x.ndim)
    idx = u < pdf(x)

    cond_fun = lambda val: jnp.logical_not(jnp.all(val[1]))
    
    def body_fun(val):
        x, idx, wkey = val
        ukey, xkey, wkey = jax.random.split(wkey, 3)
        x = jnp.where(
            jnp.expand_dims(idx, axis),
            x,
            jax.random.uniform(xkey, shape, minval=minval, maxval=maxval)
        )
        u = jnp.where(
            idx,
            -1,
            jax.random.uniform(ukey, n, maxval=maxpdf)
        )
        idx = u < pdf(x)
        return x, idx, wkey

    init_val = (x, idx, wkey)
    x, _, _ = jax.lax.while_loop(cond_fun, body_fun, init_val)
    
    return x

def importance_sampling(
    key: PRNGKeyArray,
    pdf: Callable,
    n: int,
    shape: tuple[int, ...] | int = (),
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> Array:
    """Importance Sampling
    
    Returns a sample that follows the distribution with the given probability
    density function.

    Args:
        key: a PRNG key used as the random key.
        pdf: probability distribution function. Expected signature `def
            pdf(x: Array) -> Array` where its input can have shape `shape`.
        n: positive integer, sampling size of the target distribution.
        shape: tuple of positive integers or positive integer. Initial uniform
            sample shape. Target sample shape is `(n, )+shape[1:]`.
        minval: optional, a minimum (inclusive) value broadcast-compatible with
            shape for the range (default 0).
        maxval: optional, a maximum (exclusive) value broadcast-compatible with
            shape for the range (default 1).

    Returns:
        Sample approximatly distributed by `pdf` with shape `(n, )+shape[1:]`.
    """
    
    ukey, dkey = jax.random.split(key)
    x = jax.random.uniform(ukey, shape=shape, minval=minval, maxval=maxval)
    w = pdf(x) # *jnp.prod(maxval-minval) multiplying by a constant does not
    # change jax.random.choice output.
    return jax.random.choice(dkey, x, (n, ), p=w)

def plot3D(
    f: Callable,
    minval: Array | float = 0.,
    maxval: Array | float = 1.,
    resolution: int = 100,
    levels: int = 100
) -> Any:
    minval = minval*jnp.ones(2)
    maxval = maxval*jnp.ones(2)
    x = jnp.linspace(minval[0], maxval[0], resolution)
    y = jnp.linspace(minval[1], maxval[1], resolution)
    X, Y = jnp.meshgrid(x, y)
    Z = f(jnp.stack((X, Y), axis=-1))

    south = Z[:, 0]
    north = Z[:, -1]
    west = Z[0, :]
    east = Z[-1, :]

    mosaic = [['.',    'north',   '.'],
              ['west', 'contour', 'east'],
              ['.',    'south',   '.']]
    fig, axs = plt.subplot_mosaic(
        mosaic,
        width_ratios=(1, 4, 1),
        height_ratios=(1, 4, 1),
        layout='constrained'
    )

    axs['north'].plot(x, north)
    axs['north'].tick_params(axis="x", labelbottom=False)

    axs['west'].plot(west, y)
    axs['west'].xaxis.set_inverted(True)
    
    axs['east'].plot(east, y)
    axs['east'].tick_params(axis="y", labelleft=False)

    axs['south'].plot(x, south)
    axs['south'].yaxis.set_inverted(True)

    axs['contour'].contourf(X, Y, Z, levels)
    # axs['contour'].tick_params(axis="x", labelleft=False)
    # axs['contour'].tick_params(axis="y", labelbottom=False)
    axs['contour'].set_xticklabels([])
    axs['contour'].set_yticklabels([])

    fig.colorbar(axs['contour'].pcolormesh(Z), ax=axs['contour'], location='left', pad=-.07)

    plt.show()

def LSMC(
    f: Callable,
    basis: list,
    int_basis: Array,
    key: PRNGKeyArray,
    N1: int,
    N2: int = 1,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> Array:
    
    r"""Least Squares Monte Carlo
    Evaluates the integral of the function f in the set

    .. math::
    
        \{x: \mathrm{minval} \leq x < \mathrm{maxval} \}

    using unbias Monte Carlo with Least Square:
    https://arxiv.org/abs/1806.05492.
    
    Args:
        f: a function to integrate in prod_i [minval[i], maxval[i]). For an
            array with shape `(N, ) + minval.shape` it should return another
            with shape `(N, )`.
        basis: A list of `n` linear independent functions. For an array with
            shape `(N, ) + minval.shape` it should return another with shape
            `(N, )`.
        int_basis: an array of shape `(n, )` of the integrals of the basis.
        key: a PRNG key used as the random key.
        N1: A positive integer. Number of samples for LS part. `N1 - N2` must be
            bigger than `n`.
        N2: A positive integer. Number of samples for MC. Default 1. For a
            biased estimation, set to 0.
        minval: An array or float that is the minima on the cube of integrating.
            Default 0.
        maxval: An array or float that is the maxima on the cube of integrating.
            Default 1.

    Returns:
        A 0 dimensional array estimating the integral of `f` using unbias MCLS.
    """
    
    # Setting some values for legibility
    minval, maxval = jnp.array(minval), jnp.array(maxval)
    # shape: (, ) or (d1, ..., dk)
    shape = minval.shape
    n = len(basis)

    # Sampling
    x = jax.random.uniform(
        key = key,
        shape = (N1 + N2, ) + shape,
        minval = minval,
        maxval = maxval
    ) # shape: (N1 + N2, ) or (N1 + N2, d1, ..., dk)

    F = f(x) # shape: (N1 + N2, )

    # Solving least squares
    Q, R = jax.scipy.linalg.qr(
        jnp.array([phi(x[:N1]) for phi in basis]).T,
        mode = "economic"
    ) # shape: qr((n, N1).T) -> qr((N1, n)) -> (N1, n), (n, n)
    c = jax.scipy.linalg.solve_triangular(R, F[:N1] @ Q)
    # shape: solve((n, n), (N1, ) @ (N1, n)) -> solve((n, n), (n, )) -> (n, )
    del Q, R
    
    return c.dot(int_basis) + int_basis[0] * jnp.mean(F[N1:] - c.dot(jnp.array(
        [phi(x[N1:]) for phi in basis]
    ))) # shape: (n, ).(n, ) + mean((N2, ) - (n, ).(n, N2)) -> (, ) + mean(
    # (N2, ) + (N2, )) -> (, ) + (, ) -> (, )

def quick_LSMC(
    f: Callable,
    basis: Callable,
    int_basis: Array,
    key: PRNGKeyArray,
    N1: int,
    N2: int = 1,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> Array:
    
    r"""Quicker Least Square Monte Carlo
    Evaluates the integral of the function f in the set

    .. math::
    
        \{x: \mathrm{minval} \leq x < \mathrm{maxval} \}

    using unbias Monte Carlo with Least Square:
    https://arxiv.org/abs/1806.05492. Identical to `MCLS` if 
    `basis = [lambda x: phi(x)[i] for i in range(n)]`.
    
    Args:
        f: A function to integrate over prod_i [minval[i], maxval[i]). For an
            array with shape `(N, ) + minval.shape` it should return another
            with shape `(N, )`.
        basis: function whose components are linear independent. For an array 
            with shape `(N, ) + minval.shape` it should return an array with
            shape `(N, n)`.
        int_basis: An array of shape `(n, )` of the integrals of the basis.
        key: a PRNG key used as the random key.
        N1: A positive integer. Number of samples for LS part. `N1 - N2` must be
            bigger than `n`.
        N2: A positive integer. Number of samples for MC. Default 1. For a
            biased estimation, set to 0.
        minval: An array or float that is the minima on the cube of integration.
            Default 0. Same shape as input shape of `basis`.
        maxval: An array or float that is the maxima on the cube of integration.
            Default 1. Same shape as input shape of `basis`.

    Returns:
        A float estimating the integral of `f` using unbias MCLS.
    """

    # Setting some values for legibility
    minval, maxval = jnp.array(minval), jnp.array(maxval)
    # shape: (, ) or (d1, ..., dk)
    n = len(int_basis)
    shape = minval.shape

    # Sampling
    x = jax.random.uniform(
        key = key,
        shape = (N1 + N2, ) + shape,
        minval = minval,
        maxval = maxval
    ) # shape: (N1 + N2, ) or (N1 + N2, d1, ..., dk)

    F = f(x)

    # Solving least squares
    Q, R = jax.scipy.linalg.qr(
        basis(x[:N1]),
        mode = "economic"
    ) # shape: qr((N1, n)) -> (N1, n), (n, n)
    c = jax.scipy.linalg.solve_triangular(R, F[:N1] @ Q)
    # shape: solve((n, n), (N1, ) @ (N1, n)) -> solve((n, n), (n, )) -> (n, )

    return c.dot(int_basis) + int_basis[0] * jnp.mean(
        F[N1:] - basis(x[N1:]).dot(c)
    )
    # shape: (n, ).(n, ) + mean((N2, ) - (N2, n).(n, )) -> (, ) + mean((N2, )) 
    # -> (, ) + (, ) -> (, )

class MyModel(eqx.Module):
    """
    Custom model, almost equal to `eqx.nn.MLP` but with an untrainable initial
    bias.

    Args:
        key: a `jax.random.PRNGKey` used to provide randomness for parameter
            initialisation.
        in_size: positive integer representing the input dimension. The input to
            the module should be a vector of shape `(in_size,)`.
        out_size: positive integer representing the output dimension. The output
            from the module will be a vector of shape `(out_size,)`.
        width_size: positive integer representing he size of each hidden layer.
            The underlying matrices will have shape `(width, width)`.
        depth: positive integer representing the number of hidden layers,
            including the output layer.
        activation: activation function after each hidden layer.
        init_bias: an array or float to substract to the input, nonintranable. 
            Default `0.`.
    """
    layers: list[eqx.nn.Linear, ...]
    init_bias: Array | float
    activation: Callable

    def __init__(
        self,
        key: PRNGKeyArray,
        in_size: int | Literal['scalar'],
        out_size: int | Literal['scalar'],
        width: int,
        depth: int,
        activation: Callable,
        init_bias = 0.
    ):
        keys = jax.random.split(key, depth+1)
        layers = [eqx.nn.Linear(in_size, width, key=keys[0])]
        for i in range(1, depth):
            layers.append(eqx.nn.Linear(width, width, key=keys[i]))
        layers.append(eqx.nn.Linear(width, out_size, key=keys[-1]))

        self.layers = layers
        self.init_bias = init_bias
        self.activation = activation

    def __call__(self, x: Array) -> Array:
        """
        Standard forward neural network with an initial bias.

        Args:
            x: array with expected shape `(in_size, )`.

        Returns:
            Array with shape `(out_size, )`.
        """
        x = x - jax.lax.stop_gradient(self.init_bias)
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)

    # case 'Minkoski':
    #     def loss(model, key):
    #         ikey, bkey = jax.random.split(key)
    #         x = jax.random.uniform(ikey, (N_i, d), minval=minval,
    #                                maxval=maxval)
    #         Q, R = jax.scipy.linalg.qr(vbasis(x[N:]), mode='economic')
    #         y = jax.vmap(F(model))(x)
    #         c = jax.scipy.linalg.solve_triangular(R, y[N:] @ Q)
    #         loss_i = jnp.sqrt(jnp.mean((y[:N] - vbasis(x[:N]).dot(c))**2)*integrals[0, 0])+jnp.sqrt(jnp.einsum('ii,i', integrals, c**2))

    #         x = uniform_boundary(bkey, N_b, d, minval=minval, maxval=maxval)
    #         loss_b = jnp.mean(jax.vmap(G(model))(x)**2)

    #         return loss_i + loss_b

    # case 'Minkoski optimal':
    #     def loss(model, key):
    #         ikey1, ikey2, bkey = jax.random.split(key, 3)
    #         x = MCLS_sample(ikey1, N_i - N, d, minval, maxval, basis,
    #                         indices)
    #         V = vbasis(x)
    #         V = (jnp.sqrt(len(indices)+1)
    #              *jnp.linalg.norm(V, axis=1)[:, None]
    #              *V)
    #         Q, R = jax.scipy.linalg.qr(V, mode='economic')
    #         y = jax.vmap(F(model))(x)
    #         c = jax.scipy.linalg.solve_triangular(R, y @ Q)
    #         loss_i = jnp.sqrt(jnp.einsum('ii,i', integrals, c**2))
    #         x = jax.random.uniform(ikey2, (N, d), minval=minval,
    #                                maxval=maxval)
    #         loss_i += jnp.sqrt(jnp.mean((jax.vmap(F(model))(x)
    #                                      - vbasis(x).dot(c))**2)
    #                            *integrals[0, 0])

    #         x = uniform_boundary(bkey, N_b, d, minval=minval, maxval=maxval)
    #         loss_b = jnp.mean(jax.vmap(G(model))(x)**2)

    #         return loss_i + loss_b