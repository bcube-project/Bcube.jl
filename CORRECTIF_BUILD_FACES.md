# Pourquoi le correctif `_build_faces!` a été nécessaire

Ce document explique le motif du correctif de `Bcube._build_faces!` (branche
`dev/trim-safe-mixed-cell-faces`, dérivée de `dev/juliac-trimming-mesh`). Il
décrit le déclencheur (la compilation JuliaC `--trim=safe`), pourquoi la version
précédente ne pouvait pas être compilée, pourquoi le correctif devait être fait
dans Bcube, et ce qui garantit que le comportement n'a pas changé.

## Résumé

`_build_faces!` construit les connectivités `c2f`, `f2c` et `f2n` d'un maillage à
partir de `cell2node`. Il est atteint par tout `Mesh`, donc par tout lecteur de
maillage (BcubeCGNS, BcubeGmsh, BcubeVTK). Sa boucle interne appelait
`f2n_from_c2n(cell, c2n::AbstractVector)`, dont le type de retour dépend du type
de `cell` ; dès que le vecteur des types de cellules est une `Union` (cas de tout
maillage lu dans un fichier), ce retour n'est plus inférable et **toutes** les
opérations de la boucle deviennent dynamiques. JuliaC `--trim=safe` refuse ces
appels non résolus au moment de la compilation, ce qui bloquait la construction
d'un binaire pour un maillage mixte. Le correctif garde la même géométrie
(`faces2nodes`, `facetypes`, `f2n_from_c2n`) et ne rend statique que la boucle :
un accumulateur typé (`_FaceBuilder`), une fonction par cellule qui travaille sur
un tuple de nœuds de taille statique (`_add_cell_faces!`) et un déroulage par
membre de l'union à la compilation (`@generated _build_face_indices!`). La
numérotation des faces, l'ordre des connectivités et l'API publique sont
inchangés.

## 1. Le besoin : compiler la construction de maillage en binaire

Le jalon J4 du plan JuliaC (`PLAN_JULIAC_CPU_GPU.md`, et côté consommateur
`docs/juliac-plan.md` du dépôt BcubeCGNS) consiste à produire un exécutable
autonome avec `juliac --trim=safe` pour un parcours qui lit un maillage CGNS,
construit le `Mesh` Bcube, puis calcule. Deux propriétés de `--trim=safe` sont
déterminantes :

- l'ensemble du code atteignable doit être compilé statiquement ; un appel dont
  la cible n'est pas résolue à la compilation est une **erreur de compilation**,
  pas une erreur d'exécution (`Error #n: unresolved call from statement …`,
  puis `Trim verify finished with N errors`) ;
- le mode `safe` (par opposition à `unsafe`) est celui qui continue de signaler
  ces sites, au lieu de supposer qu'ils ne seront jamais atteints. C'est le mode
  retenu par le plan : il sert de garde-fou qualité, la sortie du binaire devant
  être identique à celle de Julia interprété.

Or `Mesh` est le point d'entrée de tout maillage : `build_mesh`, puis `Mesh`,
puis `_build_faces!` dès que `buildfaces = true` (valeur par défaut). Un seul
appel dynamique dans cette chaîne suffit donc à empêcher la compilation du
binaire, pour n'importe quel cas, même si l'utilisateur ne manipule que des
quadrangles.

## 2. Le symptôme observé

### 2.1 Côté Bcube

La sonde `test/juliac/mesh.jl` exerce la construction de maillage sous JuliaC.
Sur la branche de base (`dev/juliac-trimming-mesh`), avec les fixtures mixtes
ajoutées pour couvrir le cas, la compilation échoue :

```
Compiling...
Error #1: unresolved call from statement (:(Core.apply_type(Bcube.SVector, %9))::Type{StaticArraysCore.SVector{_A}} where _A)(
  :(φ (%25 => (), %2670 => %2670))::Tuple{Vararg{Int64}}
)::Any

Stacktrace:
  [1] (::Bcube.var"#f2n_from_c2n##4#f2n_from_c2n##5"{SubArray{Int64, 1, …}, Tuple{NTuple{4, Int64}, Vararg{Tuple{Int64, Int64, Int64}, 4}}})(i::Int64)
    @ Bcube src/mesh/entity.jl:473
  [2] ntuple(f::…, n::Int64)
    @ Base ntuple.jl:19 [inlined]
  [3] f2n_from_c2n(t::Pyra5_t, c2n::SubArray{Int64, 1, Vector{Int64}, …})
    @ Bcube src/mesh/entity.jl:472
  [4] _build_faces!(c2n::MeshConnectivity{…}, celltypes::Vector{Union{Pyra5_t, Tetra4_t}})
    @ Bcube src/mesh/mesh.jl:604
  [5] Mesh(nodes::Vector{Node{3, Float64}}, celltypes::Vector{Union{Pyra5_t, Tetra4_t}}, …)
  …
  [10] mixed_arity_mesh()
    @ Main test/juliac/fixtures.jl:62
  [11] main(args::Vector{String})
    @ Main test/juliac/mesh.jl:58
```

et se termine par `Trim verify finished with 2 errors, 0 warnings.` Les deux
erreurs désignent la même instruction (le `SVector{length(map_ref[i])}` de
`f2n_from_c2n`), signalée à deux endroits de la vérification.

### 2.2 Côté BcubeCGNS

Le lecteur ne fait que construire un `Mesh` :

```julia
Bcube.Mesh(nodes, cgns_cell_entities(zoneCGNS.c2t, Val(D)), cell2nodes)
# puis mesh_with_boundaries(mesh, bcs) rattache les groupes de bord
```

Il hérite donc exactement des mêmes sites non résolus dès qu'une zone CGNS a des
sections mixtes (un fichier CGNS range ses cellules par section, et Bcube
convertit le vecteur des types en `Union` via `convert_to_vector_of_union`). Le
dépôt BcubeCGNS documente ce diagnostic et le choix de corriger Bcube plutôt que
de contourner localement (`docs/juliac-plan.md`, §11.9 « `_build_faces!` de
Bcube : correctif amont »).

### 2.3 Pourquoi les tests existants ne le voyaient pas

`rectangle_mesh`, utilisé par la plupart des sondes JuliaC, ne produit que des
quadrangles : `celltypes` est alors un `Vector{Quad4_t}`, donc `E` est un type
concret et tout le corps de `_build_faces!` est spécialisé. Le défaut
n'apparaissait que pour un maillage **mixte**, c'est-à-dire précisément le cas
des maillages lus. C'est la raison d'être des deux fixtures ajoutées à
`test/juliac/fixtures.jl` :

| fixture | mélange | ce qu'elle couvre |
|---|---|---|
| `small_mixed_mesh` | `Union{Quad4_t, Tri3_t}` | union de types de cellules, faces de même arité (arêtes), face partagée |
| `mixed_arity_mesh` | `Union{Tetra4_t, Pyra5_t}` | union de types de cellules **et** de types de faces (triangles et quadrangles) |

La seconde suffit à reproduire l'échec ci-dessus ; la première vérifie que le
correctif ne casse pas la numérotation quand deux cellules partagent une face.

## 3. Analyse : d'où vient le dynamisme

La version précédente était correcte du point de vue des *valeurs*, mais trois
propriétés se combinaient pour empêcher l'inférence. Les mesures ci-dessous
s'obtiennent avec `Base.return_types` (Julia 1.13.4) ; elles motivent chacune des
décisions du correctif.

### 3.1 `f2n_from_c2n` sur un conteneur de longueur inconnue

`f2n_from_c2n` a deux méthodes (`src/mesh/entity.jl`) : l'une prend un tuple de
nœuds, l'autre un `AbstractVector`. La boucle historique passait la tranche de
nœuds fournie par `indices(c2n)`, c'est-à-dire un `SubArray` ; les mesures
ci-dessous utilisent `Vector{Int}` (mêmes conclusions, forme plus lisible) :

```
f2n_from_c2n(::Quad4_t,        ::NTuple{4, Int}) -> NTuple{4, Tuple{Int64, Int64}}
f2n_from_c2n(::Pyra5_t,        ::NTuple{5, Int}) -> Tuple{NTuple{4, Int64}, Vararg{Tuple{Int64, Int64, Int64}, 4}}
f2n_from_c2n(::Pyra5_t,        ::Vector{Int})    -> Tuple{SVector{4, Int64}, Vararg{SVector{3, Int64}, 4}}
f2n_from_c2n(::Union{Quad4_t, Tri3_t}, ::Vector{Int}) -> Tuple{Vararg{SVector{2, Int64}}}
```

La méthode `AbstractVector` construit ses faces avec
`ntuple(…, length(map_ref))` : la **longueur** du tuple n'est pas dans le type
(`Vararg`), et la taille de chaque `SVector` est calculée à l'exécution
(`SVector{length(map_ref[i])}` avec `i` variable de boucle). D'où l'erreur de
compilation : `Core.apply_type(Bcube.SVector, %9)` où `%9` n'est pas une
constante, donc `SVector{_A} where _A` — un appel qui ne peut pas être résolu.
Tout ce qui suit la construction des faces (parcours, `Set`, `haskey`, `convert`,
`push!`) hérite de cette imprécision.

### 3.2 Le tuple des faces d'une cellule mixte est hétérogène

`faces2nodes(Pyra5_t())` vaut

```
Tuple{NTuple{4, Int64}, Vararg{Tuple{Int64, Int64, Int64}, 4}}
```

soit un quadrangle et quatre triangles : un tuple de types **différents**. Un
accès indexé par la variable de boucle (`facetypes(cell)[j]`, `map_ref[i][j]`)
n'a alors pas de type constant :

```
facetypes(::Union{Tetra4_t, Pyra5_t})[j::Int] -> Union{Quad4_t, Tri3_t}
facetypes(::Quad4_t)[j::Int]                  -> Bar2_t
```

En 2D (quadrangles et triangles) le problème ne se voit pas, car toutes les
faces sont des `Bar2_t`. Il faut donc une pyramide, un prisme ou un hexaèdre
pour le révéler — ce que fait `mixed_arity_mesh`.

### 3.3 La limite de découpage d'union de Julia

Quand le type de cellule est une `Union`, Julia compile le corps de la boucle une
fois par membre (« union splitting ») et n'entretient cette spécialisation que
jusqu'à un petit nombre de membres :

```julia
julia> Core.Compiler.InferenceParams().max_union_splitting
4
```

Une zone CGNS réelle peut mélanger davantage de types : le lecteur BcubeCGNS
construit `Vector{CellEntityD}` avec `CellEntity2D` (7 membres : `Tri3_t`,
`Tri6_t`, `Tri9_t`, `Tri10_t`, `Quad4_t`, `Quad8_t`, `Quad9_t`) et
`CellEntity3D` (5 membres : `Tetra4_t`, `Tetra10_t`, `Pyra5_t`, `Penta6_t`,
`Hexa8_t`). Les deux dépassent la limite de 4 : le découpage est donc abandonné,
le corps de la boucle est compilé **une seule fois** avec `_c::Union{…}` et
chaque appel (`nfaces`, `facetypes`, `f2n_from_c2n`) redevient dynamique.
Corriger uniquement `f2n_from_c2n` n'aurait donc pas suffi : il faut garantir
qu'un `_add_cell_faces!` est appelé avec un type de cellule **concret**, ce qui
revient à faire le découpage soi-même.

### 3.4 Bilan

Pour être compilable, la construction des faces devait satisfaire deux
conditions : (a) le type de cellule vu dans le corps doit être concret, (b) la
taille de chaque face doit venir du type, pas d'une valeur. La géométrie de
Bcube fournit déjà (b) par la méthode `f2n_from_c2n(…, ::NTuple{…})` ; encore
faut-il l'appeler avec un tuple de taille statique et une cellule concrète.

## 4. Ce que fait le correctif

Le correctif ne touche ni `faces2nodes`, ni `facetypes`, ni `f2n_from_c2n` : il
change la façon de les appeler. `_build_faces!` est découpé en trois étages.

### 4.1 `_FaceBuilder{T, FT}` : accumuler l'état dans une structure typée

Les cinq accumulateurs de la boucle (`dict_faces`, `c2f_indices`, `f2c_indices`,
`f2n_indices`, `face_types`) sont regroupés dans une structure dont les champs
sont entièrement typés, construite par `_FaceBuilder(T, FT, ncells)` :

```julia
struct _FaceBuilder{T, FT}
    dict_faces::Dict{Set{T}, T}
    c2f_indices::Vector{Vector{T}}
    f2c_indices::Vector{SVector{2, T}}
    f2n_indices::Vector{Vector{T}}
    face_types::Vector{FT}
end
```

Deux raisons. D'abord la lisibilité : les types des cinq conteneurs sont écrits
une fois, à l'endroit où ils sont créés, et chaque étage de la construction sait
exactement ce qu'il reçoit. Ensuite la robustesse vis-à-vis de l'inférence : les
accumulateurs ne sont plus des variables locales modifiées au fil d'une boucle
longue, mais des champs typés que les fonctions lisent et écrivent. Cela évite
la configuration la plus fragile pour l'inférence — une variable réassignée,
capturée par une fermeture, que Julia peut encager (`Core.Box`) et voir comme
`Any` — que le reste de ce jalon a rencontrée à plusieurs reprises.

### 4.2 `_add_cell_faces!(builder, cell, c2n, icell)` : une cellule concrète, un tuple statique

C'est le cœur du correctif. Pour une cellule, la fonction commence par :

```julia
faces = f2n_from_c2n(cell, ntuple(k -> c2n[k], Val(nnodes(cell))))
```

Deux changements par rapport à la boucle historique :

- `cell` est **concrète** (`::Quad4_t`, `::Pyra5_t`, …) : `nnodes`, `nfaces` et
  `facetypes` sont résolus statiquement ;
- la tranche `c2n` est convertie en `NTuple` de taille `Val(nnodes(cell))`, donc
  `f2n_from_c2n` prend la méthode « tuple » et renvoie un tuple dont chaque
  élément a un type connu à son indice. Le parcours `enumerate(faces)` déroule
  alors la boucle, `facetypes(cell)[j]` est constant pour chaque `j`, et
  `collect(f2n)` produit un `Vector{T}` (et non un conteneur abstrait).

Le reste de la fonction est inchangé sur le fond : une seule recherche dans
`dict_faces` par face (`get(…, zero(T))` plutôt que `haskey` puis `get`, ce qui
supprime un second accès et garde un type de retour unique), une face nouvelle
devient la face gauche de la cellule courante, une face connue devient sa face
droite.

### 4.3 `_build_face_indices!` : dérouler les membres de l'union à la compilation

L'appel « typé » de 4.2 suppose de connaître le type de cellule. Comme il vient
d'un `Vector{Union{…}}`, le déroulage est fait par une fonction générée :

```julia
@generated function _build_face_indices!(
    builder::_FaceBuilder{T, FT},
    celltypes::Vector{E},
    c2n_indices,
) where {T, FT, E}
    types = E isa Union ? Base.uniontypes(E) : Any[E]
    # … un `if _c isa $U … continue end` par membre de l'union
end
```

Pourquoi une fonction générée plutôt qu'une chaîne de `isa` écrite à la main :

- la liste des membres est **déduite** du type du vecteur (`Base.uniontypes`),
  elle ne peut pas se désynchroniser des définitions d'entités quand un type de
  cellule est ajouté ;
- le corps est spécialisé par membre, indépendamment de la limite de découpage
  d'union de 3.3 : c'est le seul moyen d'obtenir un appel statiquement dispatché
  quelle que soit la taille de l'union ;
- une garde `all(isconcretetype, types)` refuse explicitement un `E` abstrait,
  avec un message qui renvoie vers `convert_to_vector_of_union`. La version
  précédente, elle, se contentait d'être dynamique.

La fonction fait deux passes sur les cellules : un comptage
(`total += nfaces($U())`) qui alimente `sizehint!`, puis le remplissage. La
version historique appelait `sizehint!(f2c_indices, sum(nfaces, celltypes))` ;
la même optimisation est conservée, mais avec un `Int` dont le type est sûr. Le
`error(…)` placé après la chaîne de `isa` rend le cas « type inattendu »
explicite au lieu de le laisser dépendre d'une branche impossible à inférer.

### 4.4 `_build_faces!` : assemblage inchangé

`_build_faces!` se réduit à créer le `_FaceBuilder`, à appeler
`_build_face_indices!`, puis à convertir les accumulateurs en connectivités
`c2f`, `f2c`, `f2n` — exactement le code de la version précédente, à ceci près
qu'il lit `builder.<champ>` au lieu de variables locales. La structure de sortie,
les types de retour et le calcul des `numIndices` (une face de bord n'a qu'une
cellule) sont identiques.

## 5. Invariants préservés

| invariant | comment il est conservé |
|---|---|
| numérotation des faces | parcours des cellules dans l'ordre, faces dans l'ordre `faces2nodes` ; une face partagée appartient à la première cellule qui la rencontre |
| ordre des faces d'une cellule | `c2f` reçoit les indices dans l'ordre `faces2nodes` (déroulé par `enumerate(faces)`) |
| type des éléments de `face_types` | `face_storage_type(E)`, inchangé (une `Union` de types de faces pour un maillage à arités mixtes) |
| API publique | `_build_faces!` garde sa signature `(c2n, celltypes)` et son tuple de retour ; aucun changement de `Mesh`, `build_mesh` ou des accesseurs |
| performance | une seule recherche par face dans le dictionnaire, `sizehint!` conservé |

La preuve de non-régression utilisée pendant le développement compare la nouvelle
implémentation à l'ancienne sur les mêmes entrées (types de faces, `c2f`,
`f2c`, `f2n` et offsets), pour `rectangle_mesh` et pour un maillage mixte
Quad4+Tri3 ; les deux sorties sont identiques.

## 6. Options écartées

| option | pourquoi elle a été écartée |
|---|---|
| laisser `_build_faces!` tel quel et ne pas compiler les maillages mixtes | les fichiers lus sont mixtes par nature (sections CGNS) ; cela reviendrait à exclure du périmètre le cas d'usage principal du jalon |
| `--trim=unsafe` (ou désactiver la vérification) | contraire à l'exigence du plan : le mode `safe` est le garde-fou qui garantit que le binaire ne dépend d'aucun chemin dynamique |
| corriger dans BcubeCGNS | le lecteur ne fait qu'appeler `Bcube.Mesh` ; dupliquer la construction des faces y créerait une seconde implémentation à maintenir, pour un défaut qui concerne tous les lecteurs (Gmsh, CGNS, VTK) |
| garder la méthode `AbstractVector` et annoter le résultat | le paramètre manquant de `SVector` vient d'une longueur calculée à l'exécution ; aucune annotation ne peut la rendre constante |
| une chaîne de `isa` écrite à la main dans `_build_faces!` | il faudrait recopier la liste des types de cellules, qui se désynchroniserait des définitions d'entités ; la fonction générée la déduit de `E` |
| remplacer `Vector` par `SVector{4}` (taille maximale) dans `f2n_from_c2n` | masque la vraie taille des faces (2, 3 ou 4 nœuds) et fausse les connectivités ; le problème est l'indexation dynamique du tuple hétérogène, pas le conteneur |

## 7. Validation

Les deux premières lignes isolent le correctif : les fixtures et la sonde sont
identiques dans les deux exécutions, seul `src/mesh/mesh.jl` diffère (copie de la
branche de base d'un côté, correctif de l'autre).

| vérification | résultat |
|---|---|
| `test/juliac/run.jl` de Bcube (branche de base, avec les fixtures mixtes) | échec attendu : `Trim verify finished with 2 errors`, trace `f2n_from_c2n` → `_build_faces!` |
| même sonde avec le correctif | compilation réussie, 0 erreur, sortie du binaire identique à Julia (164 lignes, `diff` vide) |
| `test/juliac/mesh.jl` sur les deux fixtures | vert (`small_mixed_mesh` : 6 faces dont une partagée ; `mixed_arity_mesh` : 9 faces) |
| suites `test/mesh/*` de Bcube | 412/412 |
| pipeline BcubeCGNS (`--trim=safe`, 3 cas) | 0 erreur ; voir `docs/juliac-plan.md` §11.9 et §11.10 du dépôt BcubeCGNS |

## 8. Limites

- Les polygones et polyèdres génériques (`Poly2_t`, `Poly3_t`) n'ont ni
  `faces2nodes` ni `nfaces` utilisables : ce chemin lève une erreur, comme
  avant, mais le message de `_build_face_indices!` couvre explicitement le cas
  d'un type non concret.
- `_build_face_indices!` exige un type de cellule concret ou une `Union` de
  types concrets ; c'est ce que produit `convert_to_vector_of_union`, et un
  autre cas lève un message clair plutôt que de retomber sur du dynamisme.
- Le corps de la fonction générée doit rester du Julia valide après formatage :
  il contient des expressions citées, donc `jlfmt` doit être appliqué avec
  attention (vérifié sur ce correctif).
- Ce correctif ne traite que la construction des faces ; les autres étages du
  jalon JuliaC (domaines, espaces, assemblage) ont leurs propres documents.

## 9. Références

- `src/mesh/mesh.jl` : `_FaceBuilder`, `_add_cell_faces!`,
  `_build_face_indices!`, `_build_faces!`.
- `src/mesh/entity.jl` : `f2n_from_c2n`, `faces2nodes`, `facetypes`.
- `test/juliac/fixtures.jl`, `test/juliac/mesh.jl` : fixtures mixtes et sonde de
  construction sous JuliaC.
- `PLAN_JULIAC_CPU_GPU.md` : périmètre du jalon et contraintes de validation.
- Dépôt BcubeCGNS, `docs/juliac-plan.md` §11.9 (diagnostic et décision du
  correctif amont) et §11.10 (correctifs du lecteur qui en découlent).

