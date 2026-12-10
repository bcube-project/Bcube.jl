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
    cd "$build" || exit
    julia --project="$examples/$app" -e 'using Pkg; Pkg.instantiate()' &&
    julia --project="$examples/$app" -m "$app" "$@" > "$app-julia.txt" &&
    juliac --trim=safe --output-exe "$app" --bundle "$app" "$examples/$app" &&
    JULIA_DEPOT_PATH="$build/$app/share/julia" "$build/$app/bin/$app" "$@" > "$app-juliac.txt" &&
    diff -u "$app-julia.txt" "$app-juliac.txt"
)

run_case LinearTransport 8 6
run_case HelmholtzApp 4
run_case HybridHeat
```

- **LinearTransport** intègre le transport pendant six pas, avec le flux intérieur et les deux flux de bord.
- **HelmholtzApp** construit l'espace avec une donnée de Dirichlet et affiche les traces des matrices de rigidité et de masse avant l'application de la condition.
- **HybridHeat** assemble chaque matrice directement sur le domaine hybride de `basic_mesh()`, puis avance la température pendant cinq pas avec un flux nul au bord.

Le script `test/check_transport_assembly.jl` de BcubeAccelerated compare
les 49 degrés de liberté du transport à la référence CPU après six pas.
Il utilise la diagonale de masse assemblée sur CPU pour tester isolément les
contributions linéaires exécutées sur l'accélérateur. Sur une machine CUDA,
le lancer depuis BcubeAccelerated avec
`julia --project=test test/check_transport_assembly.jl` dans un environnement
qui référence les deux dépôts locaux.
