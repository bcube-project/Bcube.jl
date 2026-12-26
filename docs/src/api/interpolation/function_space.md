# Function spaces

# Generic
```@autodocs
Modules = [Bcube]
Pages   = ["function_space.jl"]
```

## Lagrange

For N > 1, the default version consists in "replicating" the shape functions.
If `shape_functions` returns the vector `[λ₁; λ₂; λ₃]`, and if the `FESpace` is of size `2`,
then this default behaviour consists in returning the matrix `[λ₁ 0; λ₂ 0; λ₃ 0; 0 λ₁; 0 λ₂; 0 λ₃]`.

Each diagram labels nodes by their index in `get_coords(FunctionSpace(:Lagrange, p), shape)`.
The degree-zero basis has a single node at `center(shape)`.

For the default uniform basis on the line, square and cube, the nodes form
a tensor-product grid. For degree ``p\geq1``, let ``n=p+1`` and use axis
indices ``i,j,k\in\{1,\ldots,n\}`` starting at the lowest coordinate. The
local index is ``i+n(j-1)+n^2(k-1)``, with terms for absent axes omitted.

### Line

See the [reference vertices and coordinates](@ref reference-shape-vertices) for the `Line` before reading the local node numbering below.

![Line node numbering from P0 through P3](../../assets/sketch/lagrange-line.svg)

#### Degree 0

```math
\hat\lambda_1 = 1, \qquad \nabla\hat\lambda_1 = \mathbf{0}.
```

#### Degrees 1 and higher

Let ``t_0<\cdots<t_{n-1}`` be the reference nodes. The default `Uniform`
basis of degree ``p\geq1`` uses ``n=p+1`` nodes with
``t_i=-1+2i/p``. The `Legendre` variant uses
``n=\lceil(p+1)/2\rceil`` Gauss–Legendre nodes, the roots of the Legendre
polynomial ``P_n``. The `Lobatto` variant uses
``n=\lceil(p+3)/2\rceil`` Gauss–Lobatto nodes, the endpoints and the
interior roots of ``P'_{n-1}``. For these two variants, ``p`` is the
function-space parameter and the resulting one-dimensional basis
polynomials have degree ``n-1``.

The current implementation raises an error when evaluating the
`Legendre` basis with ``p=1`` and its single node. This also affects the square, cube
and prism bases that use it.

```math
\begin{aligned}
\hat\lambda_{i+1}(t)=\ell_i(t)
 &= \prod_{\substack{0\leq j<n\\j\ne i}}\frac{t-t_j}{t_i-t_j}, \\
\ell_i'(t)
 &= \sum_{\substack{0\leq k<n\\k\ne i}}
    \frac{1}{t_i-t_k}
    \prod_{\substack{0\leq j<n\\j\ne i,\,j\ne k}}\frac{t-t_j}{t_i-t_j}.
\end{aligned}
```

For example, the default P1 basis is
``(\hat\lambda_1,\hat\lambda_2)=((1-t)/2,(1+t)/2)``.

### Square

See the [reference vertices and coordinates](@ref reference-shape-vertices) for the `Square` before reading the local node numbering below.

![Square node numbering from P0 through P3](../../assets/sketch/lagrange-square.svg)

#### Degree 0

```math
\hat\lambda_1 = 1, \qquad \nabla\hat\lambda_1 = \mathbf{0}.
```

#### Degrees 1 and higher

Take the one-dimensional basis ``\ell_i`` from [Line](@ref) along each
axis, with ``n`` nodes per axis.

```math
\begin{aligned}
\hat\lambda_{1+i+nj}(\xi,\eta) &= \ell_i(\xi)\ell_j(\eta), \\
\nabla\hat\lambda_{1+i+nj}(\xi,\eta)
 &= \begin{pmatrix}
 \ell_i'(\xi)\ell_j(\eta) \\
 \ell_i(\xi)\ell_j'(\eta)
 \end{pmatrix},
 \qquad 0\leq i,j<n.
\end{aligned}
```

### Triangle

Vertices come first, followed by nodes on the edges. The P3 triangle has two
nodes per edge, numbered in the directions `1 → 2`, `2 → 3`, and `3 → 1`.
Node 10 is inside the triangle.

See the [reference vertices and coordinates](@ref reference-shape-vertices) for the `Triangle` before reading the local node numbering below.

![Triangle node numbering from P0 through P3](../../assets/sketch/lagrange-triangle.svg)

#### Degree 0

```math
\hat\lambda_1 = 1, \qquad \nabla\hat\lambda_1 = \mathbf{0}.
```

#### Degree 1
```math
\hat{\lambda}_1(\xi, \eta) = 1 - \xi - \eta \hspace{1cm}
\hat{\lambda}_2(\xi, \eta) = \xi                \hspace{1cm}
\hat{\lambda}_3(\xi, \eta) = \eta
```

```math
\begin{aligned}
    & \nabla \hat{\lambda}_1(\xi, \eta) =
        \begin{pmatrix}
            -1 \\ -1
        \end{pmatrix} \\
    & \nabla \hat{\lambda}_2(\xi, \eta) =
        \begin{pmatrix}
            1 \\ 0
        \end{pmatrix} \\
    & \nabla \hat{\lambda}_3(\xi, \eta) =
        \begin{pmatrix}
            0 \\ 1
        \end{pmatrix} \\
\end{aligned}
```

#### Degree 2
```math
\begin{aligned}
    & \hat{\lambda}_1(\xi, \eta) = (1 - \xi - \eta)(1 - 2 \xi - 2 \eta) \\
    & \hat{\lambda}_2(\xi, \eta) = \xi (2\xi - 1) \\
    & \hat{\lambda}_3(\xi, \eta) = \eta (2\eta - 1) \\
    & \hat{\lambda}_{4}(\xi, \eta) = 4 \xi (1 - \xi - \eta) \\
    & \hat{\lambda}_{5}(\xi, \eta) = 4 \xi \eta \\
    & \hat{\lambda}_{6}(\xi, \eta) = 4 \eta (1 - \xi - \eta)
\end{aligned}
```

```math
\begin{aligned}
    & \nabla \hat{\lambda}_1(\xi, \eta) =
        \begin{pmatrix}
            -3 + 4 (\xi + \eta) \\ -3 + 4 (\xi + \eta)
        \end{pmatrix} \\
    & \nabla \hat{\lambda}_2(\xi, \eta) =
        \begin{pmatrix}
            -1 + 4 \xi \\ 0
        \end{pmatrix} \\
    & \nabla \hat{\lambda}_3(\xi, \eta) =
        \begin{pmatrix}
            0 \\ -1 + 4 \eta
        \end{pmatrix} \\
    & \nabla \hat{\lambda}_{4}(\xi, \eta) =
        4 \begin{pmatrix}
            1 - 2 \xi - \eta \\ - \xi
        \end{pmatrix} \\
    & \nabla \hat{\lambda}_{5}(\xi, \eta) =
        4 \begin{pmatrix}
            \eta \\ \xi
        \end{pmatrix} \\
    & \nabla \hat{\lambda}_{6}(\xi, \eta) =
        4 \begin{pmatrix}
            - \eta \\ 1 - 2 \eta - \xi
        \end{pmatrix} \\
\end{aligned}
```

#### Degree 3

Use barycentric coordinates ``(L_1,L_2,L_3)=(1-\xi-\eta,\xi,\eta)``.
For a directed edge ``(i,j)``, let ``a\to b`` denote the indices of
its two nodes in that direction.

```math
\begin{aligned}
\hat\lambda_i &= \tfrac12 L_i(3L_i-1)(3L_i-2), && i=1,2,3, \\
\hat\lambda_a &= \tfrac92 L_iL_j(3L_i-1), &
\hat\lambda_b &= \tfrac92 L_iL_j(3L_j-1), \\
\hat\lambda_{10} &= 27L_1L_2L_3.
\end{aligned}
```

The pairs ``(a,b)=(4,5),(6,7),(8,9)`` correspond respectively to
the edges ``(1,2),(2,3),(3,1)``. Write ``g_i=\nabla L_i`` for the
constant gradients given in Degree 1.

```math
\begin{aligned}
\nabla\hat\lambda_i &= \tfrac12(27L_i^2-18L_i+2)g_i, \\
\nabla\hat\lambda_a &= \tfrac92\big[L_j(6L_i-1)g_i + L_i(3L_i-1)g_j\big], \\
\nabla\hat\lambda_b &= \tfrac92\big[L_i(6L_j-1)g_j + L_j(3L_j-1)g_i\big], \\
\nabla\hat\lambda_{10} &= 27(L_2L_3g_1+L_1L_3g_2+L_1L_2g_3).
\end{aligned}
```

### Tetra

Vertices come first. The P2 tetrahedron has one node per edge.

See the [reference vertices and coordinates](@ref reference-shape-vertices) for the `Tetra` before reading the local node numbering below.

![Tetrahedron node numbering from P0 through P2](../../assets/sketch/lagrange-tetra.svg)

#### Degree 0

```math
\hat\lambda_1 = 1, \qquad \nabla\hat\lambda_1 = \mathbf{0}.
```

#### Degree 1

The basis consists of the barycentric coordinates
``(L_1,L_2,L_3,L_4)=(1-\xi-\eta-\zeta,\xi,\eta,\zeta)``.

```math
\begin{aligned}
\hat\lambda_i &= L_i, \qquad i=1,2,3,4, \\
\nabla L_1 &= (-1,-1,-1)^\mathsf{T}, & \nabla L_2 &= (1,0,0)^\mathsf{T}, \\
\nabla L_3 &= (0,1,0)^\mathsf{T}, & \nabla L_4 &= (0,0,1)^\mathsf{T}.
\end{aligned}
```

#### Degree 2

The vertex and edge basis functions use the same barycentric coordinates.

```math
\begin{aligned}
\hat\lambda_i &= L_i(2L_i-1), && i=1,2,3,4, \\
\hat\lambda_k &= 4L_iL_j, && \text{where node } k \text{ is the midpoint of edge } (i,j).
\end{aligned}
```

The gradients follow from the constant gradients of the barycentric coordinates.

```math
\begin{aligned}
\nabla\hat\lambda_i &= (4L_i-1)\nabla L_i, \\
\nabla\hat\lambda_k &= 4(L_i\nabla L_j + L_j\nabla L_i).
\end{aligned}
```

The SVG shows the midpoint nodes 5–10 on edges
``(1,2),(2,3),(3,1),(1,4),(2,4),(3,4)``, respectively.

This numbering also applies to the geometric nodes of `Tetra10_t`.
Its quadratic mapping is ``F(\xi,\eta,\zeta)=\sum_{k=1}^{10}\hat\lambda_k(\xi,\eta,\zeta)x_k``,
where ``x_k`` are the physical node coordinates.

### Cube

The diagram shows one slice per ``\zeta`` coordinate.

See the [reference vertices and coordinates](@ref reference-shape-vertices) for the `Cube` before reading the local node numbering below.

![Cube node numbering from P0 through P3, grouped by zeta slice](../../assets/sketch/lagrange-cube.svg)

#### Degree 0

```math
\hat\lambda_1 = 1, \qquad \nabla\hat\lambda_1 = \mathbf{0}.
```

#### Degrees 1 and higher

Take the one-dimensional basis ``\ell_i`` from [Line](@ref) along all
three axes, with ``n`` nodes per axis.

```math
\begin{aligned}
\hat\lambda_{1+i+nj+n^2k}(\xi,\eta,\zeta)
 &= \ell_i(\xi)\ell_j(\eta)\ell_k(\zeta), \\
\nabla\hat\lambda_{1+i+nj+n^2k}(\xi,\eta,\zeta)
 &= \begin{pmatrix}
 \ell_i'(\xi)\ell_j(\eta)\ell_k(\zeta) \\
 \ell_i(\xi)\ell_j'(\eta)\ell_k(\zeta) \\
 \ell_i(\xi)\ell_j(\eta)\ell_k'(\zeta)
 \end{pmatrix},
 \qquad 0\leq i,j,k<n.
\end{aligned}
```

### Prism

Each ``\zeta`` slice repeats the triangle numbering. If the triangle has
``m`` nodes, add ``m\ell`` to the triangle index on slice ``\ell``,
starting at ``\ell=0`` for the lowest ``\zeta`` coordinate.

See the [reference vertices and coordinates](@ref reference-shape-vertices) for the `Prism` before reading the local node numbering below.

![Prism node numbering from P0 through P3, grouped by zeta slice](../../assets/sketch/lagrange-prism.svg)

#### Degree 0

```math
\hat\lambda_1 = 1, \qquad \nabla\hat\lambda_1 = \mathbf{0}.
```

#### Degrees 1 through 3

For degree ``p\in\{1,2,3\}``, take the basis ``T_i^{(p)}`` of the
same degree from [Triangle](@ref) and the one-dimensional basis
``\ell_j`` from [Line](@ref). For the default uniform basis this
gives 6, 18 and 40 functions, respectively.

```math
\begin{aligned}
m &= \frac{(p+1)(p+2)}{2}, \\
\hat\lambda_{i+mj}(\xi,\eta,\zeta) &= T_i^{(p)}(\xi,\eta)\ell_j(\zeta), \\
\nabla\hat\lambda_{i+mj}(\xi,\eta,\zeta)
 &= \begin{pmatrix}
   \ell_j(\zeta)\nabla_{\xi,\eta}T_i^{(p)}(\xi,\eta) \\
   T_i^{(p)}(\xi,\eta)\ell_j'(\zeta)
 \end{pmatrix},
 \qquad 1\leq i\leq m,\quad 0\leq j<n.
\end{aligned}
```

For example, in the default P1 basis with
``(L_1,L_2,L_3)=(1-\xi-\eta,\xi,\eta)``,

```math
\hat\lambda_i=L_i\frac{1-\zeta}{2},
\qquad
\hat\lambda_{i+3}=L_i\frac{1+\zeta}{2},
\qquad i=1,2,3.
```

### Pyramid

The P1 indices follow the four base vertices around the square, then the apex.
Here P1 denotes the degree parameter of the function space. The base vertex
shape functions are rational.

See the [reference vertices and coordinates](@ref reference-shape-vertices) for the `Pyramid` before reading the local node numbering below.

![Pyramid node numbering for P0 and P1](../../assets/sketch/lagrange-pyramid.svg)

#### Degree 0

```math
\hat\lambda_1 = 1, \qquad \nabla\hat\lambda_1 = \mathbf{0}.
```

#### Degree 1

For the base vertices, use the signs
``(s_i,t_i)=(-1,-1),(1,-1),(1,1),(-1,1)`` in local order.
The implementation uses ``\varepsilon=\texttt{eps()}`` in the
denominator to avoid a singularity at the apex.

```math
\begin{aligned}
A_i &= 1+s_i\xi-\zeta, & B_i &= 1+t_i\eta-\zeta,
& D &= 1+\varepsilon-\zeta, \\
\hat\lambda_i &= \frac{A_i B_i}{4D}, && i=1,2,3,4, \\
\hat\lambda_5 &= \zeta.
\end{aligned}
```

```math
\nabla\hat\lambda_i =
\frac14\begin{pmatrix}
s_i B_i/D \\
t_i A_i/D \\
A_iB_i/D^2-(A_i+B_i)/D
\end{pmatrix},
\qquad
\nabla\hat\lambda_5=(0,0,1)^\mathsf{T}.
```

## Taylor
The `Taylor` function space approximates functions in each cell by a Taylor
polynomial of degree at most ``n``. For ``n=1`` in one dimension, the Taylor
expansion gives
```math
    \forall x \in \Omega_i,~g(x) = g(x_0) + (x - x_0) g'(x_0) + o(x)
```
where ``x_0`` is the cell center.

A Taylor P0 space uses constant polynomials (degree zero) and corresponds to
a first-order finite volume discretization.

Recall that any function space implies that any function ``g`` is interpolated by ``g(x) = \sum g_i \lambda_i(x)`` where ``\lambda_i`` are the shape functions. For a Taylor expansion, the definition of ``\lambda_i`` is not unique. For instance for the linear Taylor approximation above, we may be tempted to set ``\lambda_1(x) = 1`` and ``\lambda_2(x) = (x - x_0)``. If you do so, what are the corresponding shape functions in the reference element, the ``\hat{\lambda_i}``? We immediately recover ``\hat{\lambda_1}(\hat{x})  = 1``. For ``\hat{\lambda_2}``:
```math
    \hat{\lambda_2}(\hat{x}) = (\lambda \circ F)(\hat{x}) = (x \rightarrow x - x_0) \circ (\hat{x} \rightarrow \frac{x_r - x_l}{2} \hat{x} + \frac{x_r + x_l}{2}) = \frac{x_r - x_l}{2} \hat{x}
```
So if you set ``\lambda_2(x) = (x - x_0)`` then ``\hat{\lambda_2}`` depends on the element length (``\Delta x = x_r-x_l``), which is pointless. So ``\lambda_2`` must be proportional to the element length to obtain a universal definition for ``\hat{\lambda_2}``. For instance, we may choose ``\lambda_2(x) = (x - x_0) / \Delta x``, leading to ``\hat{\lambda_2}(\hat{x}) = \hat{x} / 2``. But we could have chosen an other element length multiple.

Don't forget that choosing ``\lambda_2(x) = (x - x_0) / \Delta x`` leads to ``g(x) = g(x_0) + \frac{x - x_0}{\Delta x} g'(x_0) Δx `` hence ``g_2 = g'(x_0) Δx`` in the interpolation.



```@autodocs
Modules = [Bcube]
Pages   = ["taylor.jl"]
```
