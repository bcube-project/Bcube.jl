# Lagrange P2 sur les tétraèdres

L’espace Lagrange P2 doit fonctionner sur `Tetra4_t` à géométrie affine et sur
`Tetra10_t` à géométrie quadratique. L’ordre local suit la topologie de
`Tetra10_t`, avec les quatre sommets suivis des six milieux d’arête.

1. **Écrire et exécuter les tests unitaires.** Étendre le bloc `Tetra` de
   `test/interpolation/test_lagrange.jl` avec le test nodal partagé, les dix
   coordonnées, le gradient et les fonctions `idof_by_*`. Ajouter un cas
   `Tetra10_t` avec un nœud d’arête déplacé dans les tests de mapping pour vérifier
   le mapping direct, le Jacobien et l’inverse. Vérifier également le type de
   la quatrième face et corriger la liste des types de faces de `Tetra10_t`
   pour qu’elle contienne quatre `Tri6_t`. Exécuter les tests avant
   l’implémentation du P2 pour constater les échecs attendus.
2. **Implémenter.** Suivre le triangle P2 pour définir les fonctions de forme et
   leurs gradients dans `tetra.jl`. Compléter `get_ndofs`, `get_coords` et les
   méthodes nécessaires à `idof_by_vertex`, `idof_by_edge`,
   `idof_by_edge_with_bounds`, `idof_by_face`, `idof_by_face_with_bounds` et
   `idof_by_volume`. Il y a un degré de liberté par sommet et par arête, six
   par face avec sa frontière, et aucun à l’intérieur des faces ou du volume.
   Construire le mapping de `Tetra10_t` avec la base P2 et s’appuyer sur les
   méthodes génériques pour le Jacobien et l’inverse.
3. **Documenter les formules et la numérotation.** Ajouter les fonctions de forme
   et leurs gradients pour chaque forme et ordre pris en charge dans
   `docs/src/api/interpolation/function_space.md`. Utiliser des formules
   générales pour les familles d’ordre arbitraire. Dans chaque section,
   ajouter un schéma SVG qui montre la numérotation locale des nœuds.
4. **Vérifier.** Relancer les tests Lagrange, de mapping et d’entités, puis la
   suite complète avec `julia --project -e 'using Pkg; Pkg.test()'`.
   Mesurer avec `@allocated` les nouvelles méthodes P2 de `tetra.jl` et le
   mapping de `Tetra10_t` dans `mapping.jl`. Préparer les entrées hors mesure
   et appeler chaque méthode une première fois pour compiler la signature
   testée. Vérifier ensuite que chaque appel alloue zéro octet.
   Générer la documentation HTML et contrôler le rendu des formules,
   l’affichage des SVG et la concordance de la numérotation avec
   `get_coords` et les fonctions `idof_by_*`.
5. **Vérifier et signaler l’écart sur le prisme P2/P3.** Vérifier avec un cas
   minimal que les indices renvoyés par `idof_by_vertex` pour les trois sommets
   du haut correspondent à leurs coordonnées dans `get_coords`. Confirmer les
   indices observés (4 à 6) et attendus (13 à 15 en P2, 31 à 33 en P3).
   Ouvrir une issue GitHub dans `bcube-project/Bcube.jl` avec le cas minimal,
   les résultats observés et attendus, et le commit testé.
6. **Corriger le résultat creux de `compute(::Integration)`.** Remplacer
   `SparseVector(n, I, V)` par `sparsevec(I, V, n)` dans
   `src/assembler/assembler.jl`. Dans `test/dof/test_meshdata.jl`, construire
   un domaine de bord dont les indices de face sont explicitement non triés.
   Vérifier les intégrales par indice de face et constater que le test échoue
   avant le correctif. Relancer le test sous Julia 1.10 et 1.13, puis la suite
   complète.

Les tests unitaires de référence ne couvrent pas le partage d’un degré de
liberté d’arête entre deux tétraèdres.

Tout commit requiert une autorisation explicite.
