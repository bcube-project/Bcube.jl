# Plan JuliaC pour Bcube et BcubeAccelerated

Les deux dépôts avancent sur `dev/juliac-trimming-mesh`, branche créée depuis leurs `main` respectifs. La branche `dev/juliac-trimming` reste la référence historique pour les exemples complets et les premiers diagnostics. Son plan se lit avec `git show dev/juliac-trimming:PLAN_JULIAC_CPU_GPU.md`.

Les validations utilisent Julia 1.13.3 et `JULIA_NUM_PRECOMPILE_TASKS=1`. Exécuter les suites Julia, les compilations JuliaC et les essais PTX en série. Les sondes historiques utilisent `/home/dev/.julia/bin/juliac --trim=safe`. Le pilote du jalon 7 installe sa propre version de JuliaC. Les exemples GPU s'exécutent avec Julia classique. Chercher des changements ciblés, conserver les contrats existants quand c'est possible et documenter les nouvelles fonctions.

Le périmètre de compilation couvre les parcours de calcul en mémoire. Les entrées-sorties de BcubeGmsh, BcubeCGNS et BcubeVTK sont hors périmètre. Le contrôle GPU porte sur la compilation des noyaux de `test/linear_transport_gpu.jl` dans BcubeAccelerated. La validation de Dirichlet se fait sur CPU.

## 1. Construction des maillages réalisée

- Bcube `3171c63` et BcubeAccelerated `7f7b441`.
- Les dictionnaires `bc_nodes` et `bc_faces` sont indexés par nom. L'union triée des clés fixe les positions denses et inclut les groupes vides. Les noms utilisent le même type `PaddedStaticString{32,0x00}` sur CPU et GPU. La capacité en octets est définie dans `src/Bcube.jl`. Les symboles des connectivités restent autorisés.
- `boundary_index` résout un nom en position dense. `boundary_tag` est son alias constant déprécié. Le constructeur historique à clés entières émet un avertissement et convertit ses entrées en dictionnaires par nom.
- JuliaC a validé le rectangle, le cercle et `basic_mesh`, ainsi que les deux signatures du constructeur avant l'ajout de l'avertissement de dépréciation. La suite Julia classique après ajout des dépréciations a passé 1 933 assertions Bcube et les deux assertions CPU de BcubeAccelerated. La construction du maillage adapté a été vérifiée sous JLArrays. [Applications de validation](tmp/juliac/MeshCheck)

## 2. Construction des domaines réalisée

- Bcube `8961250` et BcubeAccelerated `de7cc49`.
- Les sondes CPU JuliaC couvrent `CellDomain`, `InteriorFaceDomain` et `BoundaryFaceDomain` sur les rectangles et les maillages hybrides, avec des noms fixes. Les rectangles et les cercles d'ordres 1 et 2 ainsi que `basic_mesh` ont été vérifiés. Pour le cercle, la validation porte sur les cellules et les faces intérieures. Elle conserve le contrat de `BoundaryFaceDomain(mesh)` qui exige au moins un groupe de frontière. Les sélections vides de cellules et de faces intérieures produisent zéro groupe. Les 264 assertions ciblées passent en Julia classique.
- Même sur un rectangle dont le type est connu, `tuple(unique(element_types)...)` donne un type inféré de longueur indéterminée. Pour une sélection non vide de quadrangles, la valeur est `(Quad4_t(),)` mais l'inférence affiche `Tuple{Vararg{Quad4_t}}` et JuliaC rejette le `map` suivant. Les groupes CPU sont stockés dans un vecteur typé, dans l'ordre de première apparition, avec leurs indices et offsets. BcubeAccelerated adapte les indices groupe par groupe et forme un tuple pour les noyaux qui capturent le domaine via `SubDomainIterator`. [Regroupement CPU](src/mesh/domain.jl)
- Le préfixe extrait de `test/linear_transport_gpu.jl` atteint les quatre domaines sous Julia classique avec le backend CPU. Sur JLArrays, ce même préfixe passe avec deux adaptations **dans la sonde uniquement**. La première fournit le `findall` que CUDA implémente pour ses tableaux. La seconde conserve sur l'hôte le `Vector{Symbol}` vide de Dirichlet, dont le transfert bloque actuellement avant les domaines. Le transfert des domaines préparés sur CPU passe aussi sous JLArrays. La validation sur CUDA physique reste ouverte.

Les sondes et diagnostics de ce jalon sont sous `/tmp/bcube-domains-work.MtnEMt` si le workspace les conserve. Lire `DomainConstruction/src/DomainConstruction.jl`, `try.sh`, `final-compile.log`, `unit-domains.log` et `linear-transport-emulation.log`. Le diagnostic JuliaC avec un rectangle de type concret se trouve dans `/tmp/bcube-domain-check.GsN20k/ConcreteRectangleDomains-compile.log`.

## 3. Construction de FESpace et données de Dirichlet réalisée

- Bcube `3096dce` et BcubeAccelerated `8c54227` fournissent les adaptations de construction. Les noms de frontière des espaces utilisent `BoundaryName`.
- La sonde [FESpaceCheck](tmp/juliac/FESpaceCheck) isole la construction de `TrialFESpace` et `TestFESpace`. LinearTransport utilise des espaces discontinus de degré zéro sans données de Dirichlet. Helmholtz teste deux constantes puis une constante et une fonction du temps qui capture une amplitude, avec vérification de leur association aux noms de frontière. Le cas de chaleur construit des espaces Lagrange continus de degré un sur `basic_mesh()`, avec sept degrés de liberté et deux degrés partagés à l'interface quadrangle-triangle.
- Julia 1.13.3 et l'exécutable JuliaC `--trim=safe` valident les trois cas. Dans la sonde, le constructeur vararg de `Dict{String,Any}` produisait un appel non résolu à `setindex!` sous JuliaC. Chaque entrée est insérée séparément, ce qui garde son type concret visible au point d'insertion.
- Les données de Dirichlet sont testées sur CPU. JLArrays a validé l'adaptation des deux espaces de LinearTransport sans données de Dirichlet, y compris les tableaux de numérotation des degrés de liberté et le vecteur vide de `BoundaryName`. L'application des conditions et l'assemblage relèvent du jalon suivant.

Depuis la racine du dépôt, initialiser le projet avec `julia --project=tmp/juliac/FESpaceCheck -e 'using Pkg; Pkg.instantiate()'` puis lancer `julia --project=tmp/juliac/FESpaceCheck -m FESpaceCheck West East 6.0`.
Pour JuliaC, lancer `juliac --trim=safe --output-exe fespace-check --bundle bundle /chemin/vers/Bcube.jl/tmp/juliac/FESpaceCheck` depuis un répertoire de travail temporaire, puis `JULIA_DEPOT_PATH="$PWD/bundle/share/julia" bundle/bin/fespace-check West East 6.0`.
Pour l'adaptation, lancer `julia --project=/chemin/vers/environnement ../BcubeAccelerated.jl/test/check_fespace_adaptation.jl` avec un environnement qui référence les deux dépôts locaux et contient `Adapt` et `JLArrays`.

## 4. Assemblage CPU et validation PTX du transport terminés

Bcube `08a017a` et BcubeAccelerated `91cf636`. Les exécutables JuliaC `--trim=safe` de LinearTransport, Helmholtz avant application de Dirichlet et HybridHeat reproduisent les sorties de Julia classique. La sonde accélérée séparée valide l'assemblage linéaire du transport en PTX et sous JLArrays. La compilation du script GPU historique est suivie au jalon 5.

Les sondes CPU reprises de `dev/juliac-trimming` ont été exécutées sur Bcube `8aa87de` sous Julia 1.13.3. Les sources et journaux sont dans `/tmp/bcube-assembly.sygr9G`.

| Cas | Julia classique | Diagnostic JuliaC initial |
| --- | --- | --- |
| LinearTransport, six pas | 49 degrés de liberté, norme finale `2.6027196121162426` | 44 diagnostics, dont des appels non résolus à `Measure` |
| Helmholtz, avant application de Dirichlet | 16 degrés de liberté, traces de rigidité et de masse proches de `24` et `4/9` | 20 diagnostics, dont des appels non résolus à `Measure` |
| Chaleur sur `basic_mesh()`, assemblage direct du domaine hybride | Matrices de masse et de diffusion assemblées, cinq pas de temps | 36 diagnostics, dont des appels non résolus à `Measure` et à l'initialisation de la température |

Dans les trois diagnostics initiaux, JuliaC voit un paramètre de maillage abstrait dans le type du domaine transmis à `Measure`. La construction de `Mesh` est désormais annotée pour conserver le type concret, les tags des domaines CPU utilisent un intervalle de type fixe et l'allocation bilinéaire se spécialise sur le type des coefficients. Les scripts reproductibles et leurs commandes sont dans [tmp/juliac](tmp/juliac/README.md).

- Dans une copie temporaire, les annotations `@inline` aux trois niveaux de construction de `Mesh` enlèvent les diagnostics `Measure` de Helmholtz et ramènent le total de 20 à 4. Les quatre appels restants à `assemble_bilinear` reçoivent chacun une union de deux types de formes, car `domain_tags` donne un tuple vide ou un tuple d'un entier selon la sélection.
- Retourner une `UnitRange{Int}` pour les tags CPU fait disparaître cette union. La spécialisation `::Type{T}` sur l'allocation des buffers permet ensuite de résoudre les appels à `zeros(T, buffersize)`. Avec ces changements dans Bcube, Helmholtz et la chaleur hybride compilent en `--trim=safe` et leurs sorties sont identiques aux références Julia classique.
- LinearTransport révèle ensuite un appel non résolu au constructeur de `CellFunction` dans le flux entrant. Le constructeur de `PhysicalFunction` fixe le domaine physique et conserve les types de la fonction et de sa taille. LinearTransport compile alors en `--trim=safe` et sa sortie est identique à la référence Julia classique. Les journaux des trois compilations sont sous `/tmp/bcube-assembly-final`.
- La suite Bcube sous Julia classique a été interrompue dans `test_assembler.jl` après neuf minutes pour libérer le créneau de validation PTX. Les fichiers de test du maillage, des domaines, des espaces et des fonctions de cellule étaient terminés. Le journal est `/tmp/bcube-assembly-final/bcube-tests.log`.
- Le premier passage PTX sur BcubeAccelerated `0d4f33d` compile le volume et les trois spécialisations observées pour la masse, dont `gpu__mapreduce_block!`. L'émulateur s'arrête sur cette réduction. Le flux intérieur préconstruit échoue en PTX sur un argument non `isbits` et dans JLArrays sur un accès scalaire. Les opérandes de l'expression paresseuse conservent les tableaux JLArray du champ EF au moment de la spécialisation CUDA. Aucun périphérique CUDA n'est visible dans le workspace.
- Après ajout des règles `Adapt` pour `LazyOperator`, `LazyWrap`, `Side⁻` et `Side⁺`, le flux intérieur compile en PTX et son vecteur non nul concorde avec le résultat CPU en émulation JLArrays. Les journaux avant et après correction sont dans `ptx/transport.log` et `ptx/adapted/transport.log` sous le répertoire des sondes. La validation matérielle et la comparaison numérique de la masse accélérée restent ouvertes.
- Sur les sources finales des deux dépôts, la sonde séparée `test/check_transport_assembly.jl` de BcubeAccelerated compare les 49 degrés de liberté après six pas. Le volume et les flux intérieur, entrant et sortant sont assemblés sur le chemin accéléré avec une diagonale de masse calculée sur CPU. JLArrays reproduit la solution CPU et le banc valide six spécialisations PTX sur 42 lancements. Les spécialisations observées lors de l'essai séparé de la masse compilent jusqu'à la réduction que le banc ne sait pas émuler. Le journal est `/tmp/bcube-assembly-final/ptx/run.log`.

## 5. Helmholtz avec Dirichlet validé sur CPU, contrôle CUDA hors ligne

- `HelmholtzApp` applique Dirichlet après l'assemblage. Le cas par défaut impose une condition homogène sur un bord. L'option `--nonhomogeneous` impose une constante sur un bord et une fonction de la position et du temps sur l'autre.
- Sur un rectangle de 16 degrés de liberté, les 512 coefficients des matrices concordent exactement dans chaque cas. Les 16 valeurs du second membre non homogène concordent également à `t = 0.5`. La modification des lignes alloue la matrice de travail avec `similar` et appelle `transpose!` à l'aller et au retour. Pour les matrices creuses CSC, Julia sélectionne sa méthode spécialisée et évite l'appel à `halfperm!` avec une fonction de type abstrait. Les journaux sont dans `/tmp/bcube-dirichlet.grK2BX/universal`.
- La [sonde spectrale](tmp/juliac/HelmholtzApp/spectrum.jl) résout le problème généralisé sur les degrés de liberté libres du cas homogène. Elle compile avec JuliaC `--trim=safe`. Les douze valeurs propres sont identiques à la référence Julia classique.
- Les huit assertions de `test/assembler/test_dirichlet.jl` passent sous Julia classique, y compris les comparaisons de la structure creuse.
- Un contrôle ciblé compare la modification des lignes sur une matrice creuse CSC, une matrice dense et une vue dense. Les trois résultats coïncident et conservent les contributions des colonnes associées aux degrés de liberté imposés dans les lignes libres.
- Le contrôle hors ligne de `test/linear_transport_gpu.jl` réutilise ses formes et son chemin d'assemblage au degré 1, sur 25 × 25 nœuds pendant deux pas. Sous Julia 1.13.3, CUDACore compile les 26 spécialisations capturées sur 59 lancements pour `sm_80`, PTX 7.0. Cela couvre la masse, le volume, les flux intérieur, entrant et sortant, et les mises à jour. Le banc utilise JLArrays pour préparer les arguments et des opérations hôte pour la recherche d'indices, la construction creuse et la résolution de masse. La bibliothèque CUDA et le lancement sur matériel restent à vérifier. Le script temporaire et son journal sont dans `/tmp/bcube-covo-validation/transport-ptx/run.jl` et `run5.log`. La sonde PTX du jalon 4 couvre un autre parcours.

## 6. COVO validé sur CPU avec JuliaC

Bcube `a854a91`. Le contrôle CUDA du jalon 5 utilise BcubeAccelerated `91cf636`.

- [CovoApp](tmp/juliac/CovoApp) reprend le [tutoriel COVO](https://github.com/bcube-project/BcubeTutorials.jl/blob/main/src/covo/covo.jl). Le rectangle est construit en mémoire avec `Bcube.rectangle_mesh`. La projection L², la masse, les flux de volume et de faces avec les deux périodicités et le pas Euler explicite sont conservés. Une LU creuse explicite résout les systèmes de masse.
- Les domaines périodiques regroupent les types de faces dans des vecteurs typés. L'assemblage bilinéaire multifield conserve les types et les indices des composantes pendant le parcours des couples essai-test.
- Julia 1.13.3 et JuliaC `--trim=safe` donnent exactement les mêmes coefficients et le même temps final. Le cas réduit couvre 1 280 coefficients après 10 pas sur 9 × 9 nœuds. Le cas complet couvre 20 480 coefficients après 3 072 pas sur 33 × 33 nœuds, à `t = 0.00057590512076643996`. Le [comparateur](tmp/juliac/CovoApp/compare.py) reçoit les valeurs par pipe et les compare en mémoire. Les [commandes de reproduction](tmp/juliac/README.md#covo) utilisent le cas complet par défaut.
- Les 136 assertions ciblées des suites `domain`, `FESpace` et `FEFunction` passent sous Julia 1.13.3.

## 7. Contrôle du trimming dans GitHub Actions

Ajouter dans Bcube un workflow CPU pour les pull requests et les pushes sur la
branche principale. Utiliser Julia 1.13.3 et une version fixée de JuliaC.
Exécuter chaque cas sous Julia classique, le compiler avec `--trim=safe`, puis
exécuter le binaire et comparer ses résultats à la référence Julia. Les
validations restent en série avec `JULIA_NUM_PRECOMPILE_TASKS=1`. Une erreur de
compilation, d'exécution ou de comparaison fait échouer le contrôle.

Construire une petite suite dans `test/` par niveaux de complexité. Réutiliser
les mêmes petits maillages et espaces entre niveaux. Garder un seul cas
d'assemblage par cas de référence.

| Niveau | Couverture |
| --- | --- |
| Maillage | Construire un rectangle quadrangulaire et vérifier ses connectivités et ses groupes de frontière. |
| Maillage et domaines | Sur le rectangle homogène et sur `basic_mesh()` avec triangles et quadrangles, construire les domaines de cellules, de faces intérieures et de bord. Vérifier les groupes de types et leurs tailles. |
| Espaces éléments finis | Construire un espace continu et un espace discontinu. Vérifier la numérotation des degrés de liberté et l'association des valeurs de Dirichlet aux bords sur CPU. |
| Assemblage | **Helmholtz** assemble masse et rigidité et applique Dirichlet sur CPU. **LinearTransport** assemble le volume et les flux intérieur, entrant et sortant. **HybridHeat** assemble masse et diffusion sur le maillage hybride. **COVO** projette l'état initial et assemble la masse multifield et le résidu avec les deux périodicités. |

Vérifier des tailles et des valeurs numériques sur les petits cas. Pour les
assemblages, comparer les coefficients et les vecteurs en mémoire avec des
tolérances explicites. Le workflow couvre les parcours CPU et garde les
dépendances d'entrées-sorties BcubeGmsh, BcubeCGNS et BcubeVTK hors de
l'environnement de compilation. Le contrôle CUDA de LinearTransport est suivi
au jalon 5.

Une fois le workflow opérationnel et la couverture reprise dans `test/`,
déplacer les applications et sondes JuliaC ajoutées sur cette branche de
`experiment/juliac/` vers `Bcube.jl/tmp/juliac/` pour les conserver localement.
Le répertoire `tmp/` est ignoré par Git.

Le [workflow CPU](.github/workflows/JuliaC.yml) s'exécute sur les pull
requests et les pushes sur `main`. Pour le reproduire sous Julia 1.13.3,
lancer `julia --startup-file=no test/juliac/run.jl` depuis la racine du dépôt. Le pilote
installe JuliaC 0.3.12 dans un projet temporaire. Chaque binaire dispose
de son propre bundle temporaire. Le pilote lit les résultats par pipe,
compare exactement les indices et les numérotations, puis compare les
coefficients réels avec des tolérances absolue et relative de `1e-10`.

### Validation locale du 10 décembre 2026

Les sept cas passent en série avec Julia 1.13.3 et JuliaC 0.3.12
(`--trim=safe`, `JULIA_NUM_PRECOMPILE_TASKS=1`). Les assertions de chaque
cas passent dans Julia et dans le binaire.

| Cas | Valeurs concordantes |
| --- | ---: |
| Maillage | 64 |
| Domaines homogène et hybride | 28 |
| Espaces éléments finis | 43 |
| Helmholtz avec Dirichlet | 333 |
| LinearTransport au degré 1 | 304 |
| HybridHeat | 112 |
| COVO | 6 560 |
| **Total** | **7 444** |

Le premier essai du constructeur de domaine de bord sans étiquette a produit
des appels non résolus à partir de `boundary_names`. La sonde passe les noms
des groupes explicitement, comme au jalon 2. Le helper d'espace discontinu est
annoté `@inline` pour que JuliaC voie le nombre de composantes au point d'appel.

`actionlint` 1.7.7 et le contrôle de formatage Julia passent. Le journal de la
commande du workflow exécutée localement est dans
`/tmp/bcube-jalon7-julia.log`. Les applications et sondes historiques ont été
déplacées dans [tmp/juliac](tmp/juliac/README.md), ignoré par Git. La suite
`test/juliac` contient son propre projet et ses données de validation. Aucun
push effectué.

## 8. Exécuter COVO TriQuad sous JuliaC via le parcours standard

Compiler avec JuliaC `--trim=safe` et exécuter sur CPU le cas COVO TriQuad
de `benchmark/`. Le maillage doit contenir des triangles, des quadrangles
et des faces intérieures entre les deux types de cellules. Fournir le
maillage en mémoire au calcul. La lecture du fichier de maillage reste
hors périmètre.

Le pilote de mesure a compilé en choisissant explicitement la combinaison
de types de cellules avant la boucle sur les faces de chaque groupe.
Faire fonctionner le parcours standard des domaines et de l’assemblage
Bcube sur ces faces hybrides. Le pilote de validation doit appeler les
mêmes API que le benchmark, sans ajouter de spécialisation du parcours
des faces ni redéfinir de méthode Bcube. Le choix de l’implémentation
interne relève de Bcube.

Valider l’assemblage du volume et des flux de faces, y compris les deux
périodicités, et un pas Euler explicite. Comparer les vecteurs assemblés
et les coefficients après le pas à ceux de Julia classique sur le même
maillage, avec le même solveur de masse et les tolérances du jalon 7.
Exécuter les validations en série avec un seul thread et
`JULIA_NUM_PRECOMPILE_TASKS=1`.

### Validation locale

Bcube construit chaque groupe de faces avec le tuple concret de types
de face et de cellules adjacentes. Le vecteur hôte admet une union de
ces types de groupes, avec le même type pour une sélection vide.
Le choix du constructeur se fait au regroupement. Le parcours réutilise
ensuite chaque groupe avec ses indices, son tag et son offset.
BcubeAccelerated adapte les groupes du vecteur hôte en tuple avant
les lancements GPU.

Avec Julia 1.13.3 et JuliaC 0.3.12 en `--trim=safe`, les vecteurs de volume,
de surface intérieure et de mise à jour après un pas avec les deux
périodicités concordent exactement sur le maillage TriQuad du benchmark.
Les deux exécutions emploient la même LU creuse. Au total, 1 346 070 valeurs
concordent pour les 448 690 degrés de liberté.

Le [test CPU de trimming](test/juliac/covo.jl) garde le cas quadrangulaire et
ajoute un petit maillage TriQuad construit en mémoire. Les deux cas
comparent 16 940 valeurs, dont les coefficients après un pas Euler.

Après le déplacement du choix de type à la construction, les validations
CPU concordent exactement avec Julia classique. Helmholtz compare 333
valeurs, LinearTransport 304, HybridHeat 112, et le test COVO Quad et TriQuad
16 940. Le cas TriQuad complet reproduit les 1 346 070 valeurs de la
validation précédente.

Le contrôle de parcours des faces intérieures et périodiques concorde
avec le CPU sous JLArrays. Les quatre spécialisations compilent en PTX
pour `sm_80`. La validation sur matériel CUDA reste ouverte.
