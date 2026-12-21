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
3. **Documenter les formules et la numérotation.** Ajouter les fonctions de
   forme et leurs gradients dans `docs/src/api/interpolation/function_space.md`.
   Insérer sur cette page un schéma ASCII montrant les sommets 1 à 4 et les
   milieux 5 à 10 sur leurs arêtes. Utiliser un bloc Markdown sans indication
   de langage pour préserver l’alignement.
   Ajouter sur la même page des schémas SVG pour tous les éléments de Lagrange
   pris en charge. Pour chaque forme, montrer la numérotation locale des
   nœuds et préciser comment elle dépend de l’ordre.
4. **Vérifier.** Relancer les tests Lagrange, de mapping et d’entités, puis la
   suite complète avec `julia --project -e 'using Pkg; Pkg.test()'`.
   Mesurer avec `@allocated` les nouvelles méthodes P2 de `tetra.jl` et le
   mapping de `Tetra10_t` dans `mapping.jl`. Préparer les entrées hors mesure
   et appeler chaque méthode une première fois pour compiler la signature
   testée. Vérifier ensuite que chaque appel alloue zéro octet.
   Générer la documentation HTML et contrôler l’alignement du schéma ASCII,
   l’affichage des SVG et la concordance de la numérotation avec
   `get_coords` et les fonctions `idof_by_*`.

Les tests unitaires de référence ne couvrent pas le partage d’un degré de
liberté d’arête entre deux tétraèdres.

Tout commit requiert une autorisation explicite.
