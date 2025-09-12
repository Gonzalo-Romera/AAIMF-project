from PINN_MCLS import *
import jax
import optax
import opt_einsum
import numpy as np
import equinox as eqx
import jax.numpy as jnp
import matplotlib.pyplot as plt

key = jax.random.key(12092025)

# PDE definition

d = 2
p = 2
C = p*jnp.pi
f = lambda x: -d*C**2 * jnp.prod(jnp.sin(C*x), axis=-1)
F = lambda u: lambda x: rev_Laplace(u)(x) - f(x)
g = lambda x: jnp.zeros(x.shape[0])
G = lambda u: lambda x: u(x) - g(x)

true_u = lambda x: jnp.prod(jnp.sin(C*x), axis=-1)
true_u_norm = .5

minval = jnp.zeros(d)
maxval = jnp.ones(d)

# Useful functions

RE_vbasis, RE_integrals, RE_indices = get_Power_basis(15, d, True, 1)

RE = lambda key, u: jnp.sqrt(
    jnp.abs(
        MCLS(
            key,
            lambda x: (jax.vmap(u)(x) - true_u(x))**2,
            15**d*50,
            d,
            basis=MultiPowerP,
            vbasis=RE_vbasis,
            integrals=RE_integrals,
            indices=RE_indices
        )
    )
)

resolution = 100
x = jnp.linspace(minval[0], maxval[0], resolution)
y = jnp.linspace(minval[1], maxval[1], resolution)
X, Y = jnp.meshgrid(x, y)
Z = jnp.stack((X, Y), axis=-1)

N_i = 3_000
N_b = 1_500


def test(
    key,
    loss,
    number_steps = 1_000,
    M: int = 10,
    file_name: str | None = None
):
    """
    Test `M` times the trained model.

    Args:
        key: a PRNG key used as the random key.
        loss: callable, loss function to apply adam optimazer.
        number_steps: positive integer. Number of epochs.
        M: positive integers, number of testing models.
        file_name: string or None, None by default. File name to save final
            plot.
        
    Returns:
        Relative errors of `M` models.
    """
    errors = jnp.zeros(M)
    Z_sum  = jnp.zeros_like(X)
    keys   = jax.random.split(key, M)

    fig, ax = plt.subplots()
    for i in range(M):
        key_model, key_train, key_error = jax.random.split(keys[i], 3)
        model, training_data = train(
            key_train,
            get_MLP(key=key_model, in_size=d),
            loss,
            number_steps
        )
        ax.plot(training_data)
        error = RE(key_error, model)
        Z_sum += jax.vmap(jax.vmap(model))(Z)
        errors = errors.at[i].set(error)

        print(f"{f"Error of model {i}: {error}":<70}", end="\r")

    ax.set_yscale('log')
    fig.savefig(file_name+'_loss.png' if file_name is not None else None)
    
    plot3D(X, Y, jnp.abs(true_u(Z) - Z_sum/M),
           cmap="RdYlBu_r",
           vmin=0.,
           out=file_name+'_abs_error.png' if file_name is not None else None)
    return errors

key_MC, key_MCLS, key_MCLSo = jax.random.split(key, 3)


with open("report.txt", "a") as file:
    
    # MC test
    
    errors = test(
        key_MC,
        get_loss(
            F, G, "MC", N_i, N_b, d
        ),
        10_000,
        100,
        file_name="./testMC/MC"
    )
    msg = (f"MC test\n\nMean error: {jnp.mean(errors)} "
           f"Var error: {jnp.var(errors)}\n")
    
    print(msg)
    file.write(msg)
    
    # MCLS test

    msg = "MCLS test\n"
    print(msg)
    file.write(msg)
    
    max_degree = int(N_i**(1/d))
    degrees = jnp.round(jnp.linspace(2, max_degree, 10)).astype('int32')
    key_Leg, key_Pow = jax.random.split(key_MCLS)
    
    # Legendre basis
    
    key_degrees = jax.random.split(key_Leg, 10)
    
    for i in range(10):
        msg = f"\nLegendre basis of degree < {degrees[i]}\n"
        print(msg)
        file.write(msg)
        
        vLeg_basis, Leg_integrals, Leg_indices = get_Legendre_basis(
            int(degrees[i]),
            d,
            False,
            1
        )
    
        max_N = N_i - degrees[i]**d
        Ns = jnp.round(jnp.linspace(1, max_N, 10)).astype('int32')
        keys = jax.random.split(key_degrees[i], 10)
        for j in range(10):
            msg = f"MCLS with {Ns[j]} samples for MC part:\n"
            print(msg)
            file.write(msg)
    
            errors = test(
                keys[j],
                get_loss(
                    F, G, "MCLS", N_i, N_b, d, int(Ns[j]),
                    vbasis=vLeg_basis,
                    integrals=Leg_integrals,
                ),
                10_000,
                file_name=f"./testMCLS/MCLS_Leg_degree_{degrees[i]}_N_{Ns[j]}"
            )
            plt.close('all')

            msg = f"Mean error: {jnp.mean(errors)} Var error: {jnp.var(errors)}\n"
            print(msg)
            file.write(msg)
    
    # Power basis
    
    # key_degrees = jax.random.split(key_Pow, 10)
    
    # for i in range(10):
    #     msg = f"\nPower basis of degree < {degrees[i]}\n"
    #     print(msg)
    #     file.write(msg)
        
    #     vPow_basis, Pow_integrals, Pow_indices = get_Power_basis(
    #         int(degrees[i]),
    #         d,
    #         False,
    #         1
    #     )
    
    #     max_N = N_i - degrees[i]**d
    #     Ns = jnp.round(jnp.linspace(1, max_N, 10)).astype('int32')
    #     keys = jax.random.split(key_degrees[i], 10)
    #     for j in range(10):
    #         msg = f"MCLS with {Ns[j]} samples for MC part:\n"
    #         print(msg)
    #         file.write(msg)
    
    #         errors = test(
    #             keys[j],
    #             get_loss(
    #                 F, G, "MCLS", N_i, N_b, d, int(Ns[j]),
    #                 vbasis=vLeg_basis,
    #                 integrals=Leg_integrals,
    #             ),
    #             10_000,
    #             file_name=f"./testMCLS/MCLS_degree_{degrees[i]}_Pow_N_{Ns[j]}"
    #         )
    #         plt.close('all')

            # msg = (f"Mean error: {jnp.mean(errors)} "
            #        f"Var error: {jnp.var(errors)}\n")
    #         print(msg)
    #         file.write(msg)
    
    # MCLS optimal test

    msg = "MCLSo test\n"
    print(msg)
    file.write(msg)
    
    max_degree = int(N_i**(1/d))
    degrees = jnp.round(jnp.linspace(2, max_degree, 10)).astype('int32')
    key_Leg, key_Pow = jax.random.split(key_MCLSo)
    
    # Legendre basis
    
    key_degrees = jax.random.split(key_Leg, 10)
    
    for i in range(10):
        msg = f"\nLegendre basis of degree < {degrees[i]}\n"
        print(msg)
        file.write(msg)
        
        vLeg_basis, Leg_integrals, Leg_indices = get_Legendre_basis(
            int(degrees[i]),
            d,
            True,
            1
        )
    
        max_N = N_i - degrees[i]**d
        Ns = jnp.round(jnp.linspace(1, max_N, 10)).astype('int32')
        keys = jax.random.split(key_degrees[i], 10)
        for j in range(10):
            msg = f"MCLSo with {Ns[j]} samples for MC part:\n"
            print(msg)
            file.write(msg)
    
            errors = test(
                keys[j],
                get_loss(
                    F, G, "MCLS optimal", N_i, N_b, d, int(Ns[j]),
                    basis=MultiLegendreP,
                    vbasis=vLeg_basis,
                    integrals=Leg_integrals,
                    indices=Leg_indices
                ),
                10_000,
                file_name=f"./testMCLSo/MCLSo_Leg_degree_{degrees[i]}_N_{Ns[j]}"
            )
            plt.close('all')
            
            msg = (f"Mean error: {jnp.mean(errors)} "
                  f"Var error: {jnp.var(errors)}\n")
            print(msg)
            file.write(msg)
    
    # # Power basis
    
    # key_degrees = jax.random.split(key_Pow, 10)
    
    # for i in range(10):
    #     msg = f"\nPower basis of degree < {degrees[i]}\n"
    #     print(msg)
    #     file.write(msg)
        
    #     vPow_basis, Pow_integrals, Pow_indices = get_Power_basis(
    #         int(degrees[i]),
    #         d,
    #         False,
    #         1
    #     )
    
    #     max_N = N_i - degrees[i]**d
    #     Ns = jnp.round(jnp.linspace(1, max_N, 10)).astype('int32')
    #     keys = jax.random.split(key_degrees[i], 10)
    #     for j in range(10):
    #         msg = f"MCLSo with {Ns[j]} samples for MC part:\n"
    #         print(msg)
    #         file.write(msg)
    
    #         errors = test(
    #             keys[j],
    #             get_loss(
    #                 F, G, "MCLS", N_i, N_b, d, int(Ns[j]),
    #                 vbasis=vLeg_basis,
    #                 integrals=Leg_integrals,
    #             ),
    #             10_000,
    #             file_name=f"./testMCLSo/MCLSo_Pow_degree_{degrees[i]}_N_{Ns[j]}"
    #         )
    #         plt.close('all')

    #         msg = (f"Mean error: {jnp.mean(errors)} "
    #               f"Var error: {jnp.var(errors)}\n")
    #         print(msg)
    #         file.write(msg)