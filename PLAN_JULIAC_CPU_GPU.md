# Plan JuliaC pour Bcube et BcubeAccelerated

Les deux dépôts avancent sur `dev/juliac-trimming-mesh`, branche créée depuis leurs `main` respectifs. La branche `dev/juliac-trimming` reste la référence historique pour les exemples complets et les premiers diagnostics. Son plan se lit avec `git show dev/juliac-trimming:PLAN_JULIAC_CPU_GPU.md`.

Les validations utilisent Julia 1.13.3 et `JULIA_NUM_PRECOMPILE_TASKS=1`. Exécuter les suites Julia, les compilations JuliaC et les essais PTX en série. Utiliser `/home/dev/.julia/bin/juliac --trim=safe` pour les exécutables CPU. Les exemples GPU s'exécutent avec Julia classique. Chercher des changements ciblés, conserver les contrats existants quand c'est possible et documenter les nouvelles fonctions.

## 1. Construction des maillages réalisée

- Bcube `3171c63` et BcubeAccelerated `7f7b441`.
- Les dictionnaires `bc_nodes` et `bc_faces` sont indexés par nom. L'union triée des clés fixe les positions denses et inclut les groupes vides. Les noms utilisent le même type `PaddedStaticString{32,0x00}` sur CPU et GPU. La capacité en octets est définie dans `src/Bcube.jl`. Les symboles des connectivités restent autorisés.
- `boundary_index` résout un nom en position dense. `boundary_tag` est son alias constant déprécié. Le constructeur historique à clés entières émet un avertissement et convertit ses entrées en dictionnaires par nom.
- JuliaC a validé le rectangle, le cercle et `basic_mesh`, ainsi que les deux signatures du constructeur avant l'ajout de l'avertissement de dépréciation. La suite Julia classique après ajout des dépréciations a passé 1 933 assertions Bcube et les deux assertions CPU de BcubeAccelerated. La construction du maillage adapté a été vérifiée sous JLArrays. [Applications de validation](experiment/juliac/MeshCheck)

## 2. Construction des domaines réalisée

- Bcube `8961250` et BcubeAccelerated `de7cc49`.
- Les sondes CPU JuliaC couvrent `CellDomain`, `InteriorFaceDomain` et `BoundaryFaceDomain` sur les rectangles et les maillages hybrides, avec des noms fixes. Les rectangles et les cercles d'ordres 1 et 2 ainsi que `basic_mesh` ont été vérifiés. Pour le cercle, la validation porte sur les cellules et les faces intérieures. Elle conserve le contrat de `BoundaryFaceDomain(mesh)` qui exige au moins un groupe de frontière. Les sélections vides de cellules et de faces intérieures produisent zéro groupe. Les 264 assertions ciblées passent en Julia classique.
- Même sur un rectangle dont le type est connu, `tuple(unique(element_types)...)` donne un type inféré de longueur indéterminée. Pour une sélection non vide de quadrangles, la valeur est `(Quad4_t(),)` mais l'inférence affiche `Tuple{Vararg{Quad4_t}}` et JuliaC rejette le `map` suivant. Les groupes CPU sont stockés dans un vecteur typé, dans l'ordre de première apparition, avec leurs indices et offsets. BcubeAccelerated adapte les indices groupe par groupe et forme un tuple pour les noyaux qui capturent le domaine via `SubDomainIterator`. [Regroupement CPU](src/mesh/domain.jl)
- Le préfixe extrait de `test/linear_transport_gpu.jl` atteint les quatre domaines sous Julia classique avec le backend CPU. Sur JLArrays, ce même préfixe passe avec deux adaptations **dans la sonde uniquement**. La première fournit le `findall` que CUDA implémente pour ses tableaux. La seconde conserve sur l'hôte le `Vector{Symbol}` vide de Dirichlet, dont le transfert bloque actuellement avant les domaines. Le transfert des domaines préparés sur CPU passe aussi sous JLArrays. La validation sur CUDA physique reste ouverte.

Les sondes et diagnostics de ce jalon sont sous `/tmp/bcube-domains-work.MtnEMt` si le workspace les conserve. Lire `DomainConstruction/src/DomainConstruction.jl`, `try.sh`, `final-compile.log`, `unit-domains.log` et `linear-transport-emulation.log`. Le diagnostic JuliaC avec un rectangle de type concret se trouve dans `/tmp/bcube-domain-check.GsN20k/ConcreteRectangleDomains-compile.log`.

## 3. Construction de FESpace et données de Dirichlet réalisée

- Bcube `3096dce` et BcubeAccelerated `8c54227` fournissent les adaptations de construction. Les noms de frontière des espaces utilisent `BoundaryName`.
- La sonde [FESpaceCheck](experiment/juliac/FESpaceCheck) isole la construction de `TrialFESpace` et `TestFESpace`. LinearTransport utilise des espaces discontinus de degré zéro sans données de Dirichlet. Helmholtz teste deux constantes puis une constante et une fonction du temps qui capture une amplitude, avec vérification de leur association aux noms de frontière. Le cas de chaleur construit des espaces Lagrange continus de degré un sur `basic_mesh()`, avec sept degrés de liberté et deux degrés partagés à l'interface quadrangle-triangle.
- Julia 1.13.3 et l'exécutable JuliaC `--trim=safe` valident les trois cas. Dans la sonde, le constructeur vararg de `Dict{String,Any}` produisait un appel non résolu à `setindex!` sous JuliaC. Chaque entrée est insérée séparément, ce qui garde son type concret visible au point d'insertion.
- Les données de Dirichlet sont testées sur CPU. JLArrays a validé l'adaptation des deux espaces de LinearTransport sans données de Dirichlet, y compris les tableaux de numérotation des degrés de liberté et le vecteur vide de `BoundaryName`. L'application des conditions et l'assemblage relèvent du jalon suivant.

Depuis la racine du dépôt, initialiser le projet avec `julia --project=experiment/juliac/FESpaceCheck -e 'using Pkg; Pkg.instantiate()'` puis lancer `julia --project=experiment/juliac/FESpaceCheck -m FESpaceCheck West East 6.0`.
Pour JuliaC, lancer `juliac --trim=safe --output-exe fespace-check --bundle bundle /chemin/vers/Bcube.jl/experiment/juliac/FESpaceCheck` depuis un répertoire de travail temporaire, puis `JULIA_DEPOT_PATH="$PWD/bundle/share/julia" bundle/bin/fespace-check West East 6.0`.
Pour l'adaptation, lancer `julia --project=/chemin/vers/environnement ../BcubeAccelerated.jl/test/check_fespace_adaptation.jl` avec un environnement qui référence les deux dépôts locaux et contient `Adapt` et `JLArrays`.

## 4. Jalon ultérieur assemblage et exécution accélérée

Reprendre LinearTransport, Helmholtz et le cas hybride après la construction des espaces. Reproduire les diagnostics de l'ancien plan sur les révisions courantes avant de reprendre des correctifs. Pour l'accélération, distinguer la construction sur l'hôte, l'adaptation, le contrôle PTX hors ligne et le lancement CUDA physique. Le banc disponible est `/home/dev/bcube-gpu-check`.
