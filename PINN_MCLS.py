import jax
import optax
import opt_einsum
import numpy as np
import equinox as eqx
import jax.numpy as jnp
import matplotlib.pyplot as plt
from collections.abc import Callable
from typing import Literal, Any
from jaxtyping import Array, PRNGKeyArray

def Legendre(n: int, x: Array) -> Array:
    """
    Evaluates all Legendre polynomials up to a degree `n` at all entries of `x`.

    Args:
        n: positive integer, upper bound of the evaluated degree.
        x: array to evaluate at every entry.

    Returns:
        Legendre polynomials up to degree `n` evaluated at `x`.
    """

    ones = jnp.ones_like(x)
    init = (ones, ones, 0)
    
    def body(carry, _):
        pk_1, pk_2, k = carry
        pk = ((2*k+1)*x*pk_1 - k*pk_2)/(k+1)
        carry = (pk, pk_1, k+1)
        return carry, pk

    _, y = jax.lax.scan(body, init, length=n-1) # shape: (n-1, ) + x.shape

    return jnp.concatenate([ones[None, ...], y]) # shape: (n, ) + x.shape

def LegendreP(n: int, x: Array) -> Array:
    """Legendre polynomial
    Evaluates the Legendre polynomial of degree `n` on every entry of `x`. Said
    polynomial follows the recursion

    .. math::

        P_{k+1}(x) = \frac{2k+1}{k+1} x P_k(x) - \frac{k}{k+1} P_{k-1}(x).

    Args:
        n: positive integer. Degree of the polynomial.
        x: array to evaluate at every entry.

    Returns:
        Legendre polynomial of degree `n` evaluated on every entry of `x`.
    """

    ones = jnp.ones_like(x)
    init = (ones, ones)

    def body(k, val):
        pk_1, pk_2 = val
        pk = ((2*k+1)*x*pk_1 - k*pk_2)/(k+1)
        return pk, pk_1

    y, _ = jax.lax.fori_loop(0, n, body, init)

    return y

def get_Legendre_basis(
    degree: int,
    d: int,
    normalized: bool = False,
    order: 0 | 1 | 2 = 0
) -> tuple[Callable, Array] | tuple[Callable, Array, Array]:
    r"""
    Returns a basis of all multidimensional Legendre polynomials with degree up
    to `degree` and their associated index.
    
    If `order=1`, returns also its integrals over the set :math: `[0, 1]^d`.
        
    If `order=2`, returns its crossed integrals over the set :math:`[-1, 1]^d`.

    Args:
        degree: nonnegative integer denoting maximum degree of the basis.
        d: nonnegative integer denoting input dimension.
        normalized: boolean, `False` by default. Either the returned basis
            is normalized or not.
        order: 0 (default), 1 or 2. If 0, only the basis is returned. If 1, its
            integrals over the unit hypercube are returned. If 2, its crossed
            integrals over the hypercube of side length 2 centered at the origin
            are returned, that is, :math:`\int_\Omega \phi_i(x) \phi_j(x) dx`
            where :math:`\phi` is the basis and :math:`\Omega` the specified
            hypercube.

    Returns:
        A Callable whose argument accepts arrays of shape `(N, d)` and returns
        another with shape `(N, degree**d)`. The index out has shape
        `(d, degree**d)`. If `order > 0`, returns also an array of shape
        `order*(degree**d, )`.
    """

    idx = jnp.mgrid[*(d*(slice(0, degree), ))].reshape((d, degree**d))
    a   = jnp.arange(d)[..., None]
    c   = jnp.sqrt(jnp.prod(2*idx + 1, axis=0)) if normalized else 1
    phi = jax.vmap(
        lambda x: c*jnp.prod(Legendre(degree, x)[idx, a], axis=0)
    )

    match order:
        case 0:
            return phi, idx.T

        case 1:
            init = (.5, 1., 2)

            def body(carry, _):
                Ik_1, Ik_2, k = carry
                Ik = (2-k)*Ik_2/(k+1)
                carry = (Ik, Ik_1, k+1)
                return carry, Ik

            _, integrals = jax.lax.scan(body, init, length=degree-2)
            integrals = jnp.concat([jnp.array([1., .5]), integrals])

            ein_in = [integrals if i%2==0 else [i//2] for i in range(2*d)]
            integrals = jnp.einsum(*ein_in)

            return phi, c*integrals.flatten(), idx.T

        case 2:
            idx = idx.T
            integrals = jnp.diag(jnp.prod(2 / (idx + 1), axis=-1))
            return phi, integrals, idx

        case _:
            raise NotImplementedError("Only order 0, 1 and 2 supported.")

MultiLegendreP = lambda n, x: jnp.prod(
    jax.vmap(jax.vmap(LegendreP, (0, 0)), (None, 0))(n, x),
    axis=-1
)

def get_Power_basis(
    degree: int,
    d: int,
    normalized: bool = False,
    order: 0 | 1 | 2 = 0
) -> tuple[Callable, Array] | tuple[Callable, Array, Array]:
    r"""
    Returns a basis of all multidimensional Power polynomials with degree up
    to `degree` and their associated index. Said polynomials are

    .. math::

        \phi(x_1, \dots, x_d) = x_1^{e_1} \cdot \dots \cdot x_d^{e_d}

    for every multi-index exponents :math:`(e_1, \dots, e_d)`.
    
    If `order=1`, returns also its integrals over the set :math:`[0, 1]^d`.
        
    If `order=2`, returns its crossed integrals over the same set.

    Args:
        degree: nonnegative integer denoting maximum degree of the basis.
        d: nonnegative integer denoting input dimension.
        normalized: boolean, `False` by default. Either the returned basis
            is normalized or not.
        order: 0 (default), 1 or 2. If 0, only the basis is returned. If 1, its
            integrals over the unit hypercube are returned. If 2, its crossed
            integrals over the hypercube of side length 2 centered at the origin
            are returned, that is, :math:`\int_\Omega \phi_i(x) \phi_j(x) dx`
            where :math:`\phi` is the basis and :math:`\Omega` the specified
            hypercube.

    Returns:
        A Callable whose argument accepts arrays of shape `(N, d)` and returns
        another with shape `(N, degree**d)`. The index out has shape
        `(d, degree**d)`. If `order > 0`, returns also an
        array of shape `order*(degree**d, )`.
    """

    idx = jnp.mgrid[*(d*(slice(0, degree), ))].reshape((d, degree**d)).T
    c   = jnp.sqrt(jnp.prod(2*idx + 1, axis=-1)) if normalized else 1
    phi = jax.vmap(lambda x: jnp.prod(x**idx, axis = 1))

    match order:
        case 0:
            return phi, idx

        case 1:
            integrals = c*jnp.prod(1/(idx+1), axis=1)
            return phi, integrals, idx

        case 2:
            integrals = 1/jnp.prod(idx[:, None, :] + idx + 1, axis=-1)
            return phi, integrals, idx

        case _:
            raise NotImplementedError("Only order 0, 1 and 2 supported.")

MultiPowerP = lambda exp, x: jnp.prod(x**exp, axis=1)

def MCLS_sample(
    key: PRNGKeyArray,
    N: int,
    d: int,
    minval: Array | float = 0.,
    maxval: Array | float = 1.,
    basis: Callable = MultiLegendreP,
    indices: Array | None = None
) -> Array:
    """
    Returns a sample from the optimal distribution for MCLS with `basis` as
    basis. Based on Importance Sampling.

    Args:
        key: a PRNG key used as the random key.
        N: positive integer denoting the size of the sample.
        d: positive integer denoting the dimension of the sample.
        minval: optional, a minimum (inclusive) value broadcast-compatible with
            shape for the range (default 0).
        maxval: optional, a maximum (exclusive) value broadcast-compatible with
            shape for the range (default 1).
        basis: callable with signature `def basis(index: Array, x: Array) ->
            Array` where expected:
                `x.shape = (_, d)`;
                `index.shape = indices[0].shape`;
                `basis(indices[0], x).shape = (n, )` if `x.shape = (n, d)`.
        indices: array that parametrizes the basis. By default `None`, in which
            case, indices for Legendre polynomial basis are constructed and
            `basis` becomes `MultiLegendreP`.

    Returns:
        Array of shape `(N, d)`, sample from the optimal distribution.
    """

    if indices is None:
        degree = jnp.floor(jnp.power(N/10, 1/d)).astype('int32')
        indices = jnp.mgrid[*(d*(slice(0, degree), ))].reshape((d, degree**d)).T
        basis = MultiLegendreP

    n = len(indices)
    k = N // n + 1

    xkey, ckey = jax.random.split(key)
    basis = jax.vmap(basis, (0, 0))
    k2 = k*2

    x = jax.random.uniform(key, (n, k2, d), minval=minval, maxval=maxval)
    w = basis(indices, x)**2 # w.shape = (2*n, k)

    x = x.reshape((n*k2, d))
    w = w.reshape((n*k2, ))

    return jax.random.choice(ckey, x, (n*k, ), p=w)

def MCLS(
    key: PRNGKeyArray,
    f: Callable,
    N1: int,
    d: int,
    N2: int = 1,
    sampling: Literal['optimal'] | Literal['uniform'] | Array = 'optimal',
    basis: None | Callable = None,
    vbasis: None | Callable = None,
    integrals: None | Array = None,
    indices: None | Array = None
) -> Array:
    """Monte Carlo Least Squares
    Evaluates the integral of the function f in the set
    :math:`[0, 1]^d` using unbias Monte Carlo with Least Squares:
    https://arxiv.org/abs/1806.05492.
    
    Args:
        key: a PRNG key used as the random key.
        f: function to integrate over the unit hypercube.
        N1: positive integer. Number of samples for LS part.
        d: positive integer denoting the dimension of the sample.
        N2: positive integer. Number of samples for MC. Default 1. For a
            biased estimation, set to 0. `N1 - N2` must be bigger than `n`.
        sampling: `'optimal'`, `'uniform'` or array. Sample to perform MCLS.
        basis: parametriced function. Singular element of the basis.
        vbasis: function whose components are linear independent. For an array
            with shape `(N, d)` it should return an array with shape `(N, n)`.
        integrals: an array of shape `(n, )` of the integrals of the basis.
        indices: array that parametrices the basis.

    Returns:
        A float estimating the integral of `f` using unbias MCLS.
    """

    xkey, bkey = jax.random.split(key)
    if vbasis is None:
        degree = jnp.floor(jnp.power(N1/10, 1/d)).astype('int32')
        vbasis, integrals, indices = get_Legendre_basis(degree, d, 1)
        basis = MultiLegendreP
    
    match sampling:
        case 'optimal':
            x = MCLS_sample(xkey, N1, d, basis=basis, indices=indices)
            V = vbasis(x)
            W = jnp.sqrt(len(indices)) / jnp.linalg.norm(V, axis=-1,
                                                         keepdims=True)
            V = W*V
            F = f(x)*W[:, 0]

        case 'uniform':
            x = jax.random.uniform(xkey, (N1, d))
            V = vbasis(x)
            F = f(x)

        case _:
            x = sampling
            V = vbasis(x)
            F = f(x)

    b = jax.random.uniform(bkey, (N2, d))

    Q, R = jax.scipy.linalg.qr(V, mode="economic")
    c = jax.scipy.linalg.solve_triangular(R, F @ Q)

    return c.dot(integrals) + integrals[0] * jnp.mean(f(b) - vbasis(b).dot(c))

def fwd_Laplace(f: Callable):
    r"""
    Returns the laplacian of f:

    ..math::
        \Delta f := \sum_{i=1}^n \frac{\partial f}{\partial x_i}

    Args:
        f: Callable, pure function.

    Returns:
        Laplacian of `f` using forward automatic differentiation.

    Notes:
        If :math:`f:R^m \leftarrow R^n` with `n` > `m`, use `rev_Laplace` unless
        memory is limited.
    """
    return lambda x, *args, **kargs: jnp.trace(jax.jacfwd(jax.grad(f))(x, *args,
                                                                       **kargs))
def rev_Laplace(f):
    r"""
    Returns the laplacian of f:

    ..math::
        \Delta f := \sum_{i=1}^n \frac{\partial f}{\partial x_i}

    Args:
        f: Callable, pure function.

    Returns:
        Laplacian of `f` using reversal automatic differentiation.

    Notes:
        If :math:`f:R^m \leftarrow R^n` with `n` < `m`, use `fwd_Laplace`.
    """
    return lambda x, *args, **kargs: jnp.trace(jax.jacrev(jax.grad(f))(x, *args,
                                                                       **kargs))

def uniform_boundary(
    key: PRNGKeyArray,
    N: int = 1,
    d: int = 1,
    minval: Array | float = 0.,
    maxval: Array | float = 1.
) -> Array:
    r"""
    Samples uniformly over the boundary of

    ..math::
        \{x: \mathrm{minval} \leq x < \mathrm{maxval} \}.

    Args:
        key: a PRNG key used as the random key.
        N: positive integer representing the number of samples.
        d: positive integer representing the dimension.
        minval: minimum (inclusive) value on the sampled cube.
        maxval: maximum (exclusive) value on the sampled cube.

    Returns:
        An array of shape `(N, d)`, sample over the hypercube.
    """
    
    # Setting some values for legibility
    size = N*d

    # Generating different PRNG keys
    key_sample, key_int1, key_int2 = jax.random.split(key, 3)

    # Sample first in the unit cube
    x = jax.random.uniform(
        key_sample,
        shape = (size, )
    )

    # Indices on which the sample will take values over the boundary
    indices = jax.random.randint(
        key_int1,
        shape = (N, ),
        minval = 0,
        maxval = d
    ) + jnp.arange(0, size, d)

    # Choosing which value will take, either the minimum (0) or the maxmimum (1)
    minmax = jax.random.randint(
        key_int2,
        shape = (N, ),
        minval = 0,
        maxval = 2
    )

    # Replacing `x`'s entries at random indices
    x = x.at[indices].set(minmax).reshape((N, d))

    # Rescaling
    x = x * (maxval - minval) + minval
    return x

def get_loss(
    F: Callable,
    G: Callable,
    loss_name: Literal["MC"] | Literal["MCLS"] | Literal["MCLS optimal"],
    N_i: int,
    N_b: int,
    d: int,
    N: int = 1,
    minval: Array | float = 0,
    maxval: Array | float = 1,
    basis: Callable | None = None,
    vbasis: Callable | None= None,
    integrals: Array | None = None,
    indices: Array | None = None
):
    r"""
    Loss function construction.

    Args:
        F: callable, differential operator. For an input callable, expected to
            return a scalar function.
        G: callable, boundary operator. For an input callable, expected to
            return a scalar function.
        loss_name: `'MC'`, `MCLS` or `MCLS optimal`.
        N_i: positive integer. Number of samples on the interior of
            :math:`\{x: minval < x < maxval\}`.
        N_b: positive integer. Number of samples on the boundary of the same
            set.
        d: positive integer representing the dimension of the set.
        N: nonnegative integers. Number of samples for MC part in the MCLS
            algorithm. Only used if `loss_name` is `"MCLS"` or
            `"MCLS optimazed"`.
        minval: minimum (inclusive) value on the sampled cube.
        maxval: maximum (exclusive) value on the sampled cube.
        basis: parametriced function. Singular element of the basis. Only used
            if `loss_name` is `"MCLS optimazed"`.
        vbasis: function whose components are linear independent. For an array 
            with shape `(N, d)` it should return an array with shape `(N, n)`.
            Only used if `loss_name` is `"MCLS"` or `"MCLS optimazed"`.
        integrals: an array of shape `(n, )` of the integrals of the basis. Only
            used if `loss_name` is `"MCLS"` or `"MCLS optimazed"`.
        indices: array that parametrices the basis. Only used
            if `loss_name` is `"MCLS optimazed"`.
        
    Returns:
        Loss function.
    """
    
    match loss_name:
        case 'MC':
            # Standard loss for PINNs
            def loss(model, key):
                ikey, bkey = jax.random.split(key)
                x = jax.random.uniform(ikey, (N_i, d), minval=minval,
                                       maxval=maxval)
                loss_i = jnp.mean(jax.vmap(F(model))(x)**2)

                x = uniform_boundary(bkey, N_b, d, minval=minval, maxval=maxval)
                loss_b = jnp.mean(jax.vmap(G(model))(x)**2)

                return loss_i + loss_b

        case 'MCLS':
            def loss(model, key):
                ikey, bkey = jax.random.split(key)
                x = jax.random.uniform(ikey, (N_i, d), minval=minval,
                                       maxval=maxval)
                Q, R = jax.scipy.linalg.qr(vbasis(x[N:]), mode='economic')
                y = jax.vmap(F(model))(x)**2
                c = jax.scipy.linalg.solve_triangular(R, y[N:] @ Q)
                loss_i = (jnp.mean(y[:N] - vbasis(x[:N]).dot(c))*integrals[0]
                         + integrals.dot(c))

                x = uniform_boundary(bkey, N_b, d, minval=minval, maxval=maxval)
                loss_b = jnp.mean(jax.vmap(G(model))(x)**2)

                return loss_i + loss_b

        case 'MCLS optimal':
            def loss(model, key):
                ikey1, ikey2, bkey = jax.random.split(key, 3)
                x = MCLS_sample(ikey1, N_i - N, d, minval, maxval, basis,
                                indices)
                V = vbasis(x)
                W = jnp.sqrt(len(indices)) / jnp.linalg.norm(V, axis=1,
                                                             keepdims=True)
                V = W * V
                
                Q, R = jax.scipy.linalg.qr(V, mode='economic')
                y = W[:, 0]*jax.vmap(F(model))(x)**2
                c = jax.scipy.linalg.solve_triangular(R, y @ Q)
                loss_i = integrals.dot(c)
                x = jax.random.uniform(ikey2, (N, d), minval=minval,
                                       maxval=maxval)
                loss_i += integrals[0] * jnp.mean(
                    jax.vmap(F(model))(x)**2 - vbasis(x).dot(c)
                )

                x = uniform_boundary(bkey, N_b, d, minval=minval, maxval=maxval)
                loss_b = jnp.mean(jax.vmap(G(model))(x)**2)

                return loss_i + loss_b

        case _:
            raise NotImplementedError(
                f"The loss function {loss_name} is not implemented, only 'MC', "
                f"'MCLS' and 'MCLS optimal' available"
            )
                
    return loss

def get_MLP(
    key: PRNGKeyArray,
    in_size: int | Literal["scalar"],
    out_size: int | Literal["scalar"] = 'scalar',
    width_size: int = 100,
    depth: int = 3,
    activation: Callable = jnp.tanh
):
    """
    Returns Equinox's Multi-Layer Perceptron.

    Args:
        key: A `jax.random.PRNGKey` used to provide randomness for parameter
            initialisation.
        in_size: The input size. The input to the module should be a vector of
            shape `(in_features,)`
        out_size: The output size. The output from the module will be a vector
            of shape `(out_features,)`.
        width_size: The size of each hidden layer.
        depth: The number of hidden layers, including the output layer. For
            example, `depth=2` results in an network with layers: 
            [`Linear(in_size, width_size)`, `Linear(width_size, width_size)`,
            `Linear(width_size, out_size)`].
        activation: The activation function after each hidden layer. Defaults
            to tanh.

    Returns:
        Multi-Layer Perceptron.
    """
    return eqx.nn.MLP(
        in_size = in_size,
        out_size = out_size,
        width_size = width_size,
        depth = depth,
        activation = activation,
        key = key
    )

def plot3D(
    X, Y, Z,
    levels: int = 100,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None, 
    out: str | None = None
) -> None:
    """
    Plot contour and boundary values of `Z`.

    Args:
        X, Y, Z: x, y and z axes.
        levels: number of levels for contourf plot.
        cmap: color map name.
        vmin: minimum value for contourf plot.
        vmax: maximum value for contourf plot.
        out: string or None (default). If string, file name to save
            plot. If None, the plot is shown.

    Returns:
        None. Shows figure and saves figure if `file_name` is not `None`.
        
    """

    south = Z[:, 0]
    north = Z[:, -1]
    west = Z[0, :]
    east = Z[-1, :]

    mosaic = [['top', '.'],
              ['contour', 'left']]
    fig, axs = plt.subplot_mosaic(
        mosaic,
        width_ratios=(4, 1),
        height_ratios=(1, 4),
        layout='constrained'
    )

    axs['top'].plot(X[0, :], north)
    axs['top'].plot(X[0, :], south)
    axs['top'].tick_params(axis="x", labelbottom=False)
    
    axs['left'].plot(east, Y[:, 0])
    axs['left'].plot(west, Y[:, 0])
    axs['left'].tick_params(axis="y", labelleft=False)

    axs['contour'].contourf(X, Y, Z,
                            levels=levels, cmap=cmap, vmin=vmin, vmax=vmax)

    fig.colorbar(
        axs['contour'].contourf(X, Y, Z,
                                levels=levels, cmap=cmap, vmin=vmin, vmax=vmax),
        ax=axs['contour'],
        location='left'
    )

    if out is not None:
        fig.savefig(out)
    else:
        fig.show()

def train(
    key: PRNGKeyArray,
    model: Callable,
    loss: Callable,
    number_steps: int = 1_000,
    learning_rate: float = 1e-3,
    printing: bool = True
) -> tuple[Callable, Array]:
    """
    Train model function.

    Args:
        model: callable, model to train.
        key: a PRNG key used as the random key.
        loss: callable, loss function to apply adam optimazer.
        number_steps: positive integer. Number of epochs.
        learning_rate: float, learning rate for adam optimazer.
        printing: bool, whether print training progress.

    Returns:
        Trained model and an array, loss values at every step.
    """

    compute_loss = eqx.filter_value_and_grad(loss)

    @eqx.filter_jit
    def make_step(
        model: Callable, 
        key: PRNGKeyArray,
        opt_state
    ):
        loss, grads = compute_loss(model, key)
        updates, opt_state = optimazer.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return loss, model, opt_state

    optimazer = optax.adam(learning_rate)
    opt_state = optimazer.init(eqx.filter(model, eqx.is_inexact_array))
    training_data = np.zeros((number_steps, ))

    k = 20/number_steps
    prev = (int(k), 0)
    keys = jax.random.split(key, number_steps)

    for step in range(1, number_steps+1):
        loss, model, opt_state = make_step(model, keys[step-1], opt_state)
        loss = loss.item()
        training_data[step-1] = loss

        new = int(k*step)
        if printing and new > prev[0]:
            print(f"Progress: {new*"█":<20} "
                  f"Mean: {np.mean(training_data[prev[1]: step]):7.7e} "
                  f"Var: {np.var(training_data[prev[1]: step]):7.7e} ",
                  end="\r")
            prev = (new, step-1)

    return model, jnp.array(training_data)