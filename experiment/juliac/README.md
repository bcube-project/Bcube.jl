# Validation de l'assemblage avec JuliaC

Depuis ce dossier, utiliser Julia 1.13.3 et exécuter les validations en série.
Les commandes ci-dessous compilent dans un répertoire temporaire.

```sh
export JULIA_NUM_PRECOMPILE_TASKS=1
examples="$PWD"
build=$(mktemp -d)

run_case() (
    app=$1
    shift
    work=$(mktemp -d "$build/$app.XXXXXX") || exit
    cd "$work" || exit
    julia --project="$examples/$app" -e 'using Pkg; Pkg.instantiate()' &&
    julia --project="$examples/$app" -m "$app" "$@" > "$app-julia.txt" &&
    juliac --trim=safe --output-exe "$app" --bundle "$app" "$examples/$app" &&
    JULIA_DEPOT_PATH="$work/$app/share/julia" "$work/$app/bin/$app" "$@" > "$app-juliac.txt" &&
    diff -u "$app-julia.txt" "$app-juliac.txt"
)

run_case LinearTransport 8 6
run_case HelmholtzApp 4
run_case HelmholtzApp 4 --nonhomogeneous
run_case HybridHeat
```

- **LinearTransport** intègre le transport pendant six pas, avec le flux intérieur et les deux flux de bord.
- **HelmholtzApp** affiche tous les coefficients des matrices de rigidité et de masse après application de Dirichlet. Par défaut, la condition est homogène sur `xmin`. L'option `--nonhomogeneous` impose une valeur constante sur `xmin` et une fonction de la position et du temps sur `xmax`. Elle affiche aussi le second membre à `t = 0.5`.
- **HybridHeat** assemble chaque matrice directement sur le domaine hybride de `basic_mesh()`, puis avance la température pendant cinq pas avec un flux nul au bord.

Pour comparer les valeurs propres du cas Helmholtz homogène, compiler la sonde
spectrale séparément. Elle résout le problème sur les degrés de liberté libres.

```sh
(
    project="$examples/HelmholtzApp"
    work=$(mktemp -d "$build/spectrum.XXXXXX") || exit
    cd "$work" || exit
    julia --project="$project" "$project/spectrum.jl" 4 > spectrum-julia.txt &&
    juliac --trim=safe --output-exe helmholtz-spectrum --bundle spectrum --project "$project" "$project/spectrum.jl" &&
    JULIA_DEPOT_PATH="$work/spectrum/share/julia" "$work/spectrum/bin/helmholtz-spectrum" 4 > spectrum-juliac.txt &&
    diff -u spectrum-julia.txt spectrum-juliac.txt
)
```

Le script `test/check_transport_assembly.jl` de BcubeAccelerated compare
les 49 degrés de liberté du transport à la référence CPU après six pas.
Il utilise la diagonale de masse assemblée sur CPU pour tester isolément les
contributions linéaires exécutées sur l'accélérateur. Sur une machine CUDA,
le lancer depuis BcubeAccelerated avec
`julia --project=test test/check_transport_assembly.jl` dans un environnement
qui référence les deux dépôts locaux.
