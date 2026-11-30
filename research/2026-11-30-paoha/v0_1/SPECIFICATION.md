# Penrose–Argon Optical History Algebra (PAOHA)

Version 0.1 — foundational research specification, 2026-11-29

**Dedication.** Named in honor of Sir Roger Penrose, whose geometric representations inspired this research, and Gemini–Argon, the original AI research collaborator that helped explore the unconventional computational possibilities of those representations. The name acknowledges inspiration, not personal endorsement by Penrose. This construction is not the Penrose transform, a quantum theory, or a claim of mathematical priority over partial-map, transfer-operator, or integral-geometric methods.

**Principle:** The observation is not the fundamental object. The fundamental object is the mathematical structure from which observations can be reconstructed.

## 1. Types and conventions

Let X, Y be optical state spaces, e.g. oriented rays together with chart/sheet, wavelength, time, medium and any other variables required to make continuation Markovian. Let L_X and L_Y be radiance fibers (or other explicitly typed optical payloads). A history H: X → Y is a partial map T: Ω → Y, Ω ⊆ X, with a backward optical transfer C_x: L_{T(x)} → L_x, and J_x = dT_x wherever defined. This gives the original four components H=(T,Ω,C,J). At the representation level retain ordered primitive word/event maps, geometric context and parameters, boundary ownership and branch/termination status. A tuple containing only a final map is insufficient to recover intermediate events. J is derived structure, not an independently adjustable tensor. In open smooth interiors use differentiable maps; boundary derivatives and singularities require separate contracts. The general set-theoretic composition theorem does not require smoothness.

Convention a⋆b means execute a then b. T is forward transport, not the inverse/unfolding convention used for virtual targets in the prior mirror experiment. In particular R_i1⋯R_in unfolds a virtual target, while the forward direction transformation R_in⋯R_i1 is its inverse for the rational orthogonal reflections here. The implementation below is an affine state/direction fragment, not a full physical event map for curved or planar mirrors.

## 2. Composition and proof

For compatible a:X→Y and b:Y→Z, define

- Ω_ab = {x ∈ Ω_a : T_a(x) ∈ Ω_b} = Ω_a ∩ T_a^{-1}(Ω_b).
- T_ab(x) = T_b(T_a(x)).
- C_ab,x(L) = C_a,x(C_b,T_a(x)(L)).
- J_ab,x = J_b,T_a(x) J_a,x where both are differentiable and composition is locally defined.
- word_ab = concatenate(word_a, word_b). Keep intermediate event maps for reconstruction.

The preimage denotes a set inverse image, not a requirement that T be invertible. For three histories, either grouping has domain {x ∈ Ω_a: T_a(x) ∈ Ω_b and T_b(T_a(x)) ∈ Ω_c}. Both forward actions are T_c(T_b(T_a(x))); both backward optical actions are C_a,x(C_b,T_a(x)(C_c,T_b(T_a(x))(L))). Function composition is associative; the derivative identity follows by the chain rule and matrix associativity on the differentiability locus. Word concatenation is associative. These statements prove exact associativity (not just numerical agreement). No equality of approximate interval widths or computational costs is implied by associativity.

For affine radiance C_x(L)=E(x)+M(x)L, where M acts between the appropriate fibers, E_ab=E_a+M_a(E_b∘T_a), M_ab=M_a(M_b∘T_a). Operators need not commute. Positivity and conservation require separate material assumptions. In the test fragment M is diagonal with 0≤m_i≤1 and 0≤e_i≤1−m_i so [0,1]^3 is invariant; this does not establish general energy conservation or physical radiometry.

Identity on X has Ω=X, T=id, C=id, J=I, empty word. Direct substitution proves both identities. Thus compatible histories form a category in the semantic formulation (a monoid at a single object). No assertion that all histories form a group or a vector space. A partial identity on A⊆X has T=id|A and identity transfer; composing two such restrictions gives the intersection. In the semantic quotient all empty maps of a given type agree; an empty history is absorbing for well-typed composition. The provenance representation can distinguish different empty words/domains and is not that quotient. No algorithm for canonical equivalence/emptiness of arbitrary predicates is provided.

## 3. Inverses, reconstruction and information loss

If T:Ω→T(Ω) is a bijection, its geometric inverse is defined on T(Ω), not on all Y in general. If smooth with invertible differential on appropriate open neighborhoods, J_inv(T(x))=J_x^{-1}. Their composites are partial identities. A complete history inverse additionally needs an inverse optical transfer on the relevant payload spaces and appropriate domain/provenance conditions. An opaque operator M=0 destroys input radiance information. Inversion of an attenuating map may be algebraically possible yet violate physical positivity, be ill-conditioned, or be physically unrealizable. Terminal pixel integration is typically many-to-one. Neither increasing precision nor changing charts can remove a genuine observational nullspace.

Counterexample to storing T alone: a reflection with admissible half-space x>0 maps it to x<0. Composing the same restricted reflection twice gives an empty domain, although the composed matrix is identity. A different second reflection with domain x<0 gives the identity restricted to x>0. Even if both final maps agree, the ordered paths can differ. Store the word and evaluable constituent maps. For a full physical trajectory, the state must also supply the event positions, path lengths and all quantities needed to reconstruct them; direction alone is not sufficient. The prior two-mirror unfolding reconstruction supplies these under its specific scene assumptions.

## 4. Parameter differential

For a shared scene/camera parameter q, write K_a=∂_q T_a at fixed input x. The full derivative of composed transport with respect to q at fixed initial x is K_ab(x,q)=J_b(T_a(x,q),q)K_a(x,q)+K_b(T_a(x,q),q). For an input x(q), add J_ab dx/dq. Equivalently lift to (x,q) and use block derivative [[J,K],[0,I]]. Differentiate C and predicates separately, including direct parameter dependence and dependence through T. The exact affine prototype stores only J=A; its tests independently compare this K recurrence with polynomial coefficient convolution, not a full parametric history implementation.

## 5. Branching and observations

A deterministic path partition requires disjoint interiors, explicit boundary ownership and completeness relative to the model (including miss/absorption/cap exhaustion). On an overlapping deterministic domain, refuse double counting unless a unique precedence rule is proved. Physically split radiance (reflection/transmission, scattering) is different: branches may share input domain and must carry appropriate transfer weights with an explicit transport/conservation model. A sum over histories is valid only with that semantics, not from a bare set union. A history graph can share ordered prefixes; matching final transformations does not prove equivalent continuations, admissibility or optical transfer. Computational savings require benchmarks and a cache identity that includes all relevant context.

For pixel footprint P, measure μ (chart area, solid angle, or sensor response as declared), and terminal field L, observation I(P)=1/μ(P) Σ_p ∫_{P∩Ω_p} C_p,x(L(T_p(x))) dμ(x), subject to the stated partition or physically weighted branching assumptions. Retain unresolved measure with conservative contribution bounds; do not silently discard it. For regular moving boundaries and fixed pixel measure, differentiating requires the interior derivative plus boundary flux (jump in contributions times signed normal velocity). With implicit F(x,q)=0 and Ω={F≥0}, outward velocity is ∂_q F/|∇_x F|. At tangency, coincident boundaries, changing topology, or failure of differentiability/integrability, the formula may require special treatment; report unresolved/one-sided bounds rather than claiming a derivative. Independent color, coverage and derivative error ledgers are required. Observation Jacobian rank is local, parameterization-dependent and does not prove global uniqueness.

## 6. Representation covariance

For coordinate changes φ:X→X' and ψ:Y→Y' that are local diffeomorphisms, T'=ψ∘T∘φ^{-1}, Ω'=φ(Ω), J'_{φ(x)}=Dψ_{T(x)} J_x Dφ^{-1}_{φ(x)}. Transfer transforms with its declared fiber maps. Change of chart must preserve the sensor measure by the appropriate Jacobian density (uniform stereographic/perspective area is not automatically uniform solid angle). Projective spinor gauge equivalence requires nonzero homogeneous representatives and gauge-invariant predicates/observables, or explicit covariant fiber data. The earlier exact incidence polynomial and two-chart experiments motivate this interface; not implemented by this affine fragment.

## 7. Exact reference fragment and results

`paoha.py`: rational affine maps x↦Ax+b, finite conjunctions of strict/closed affine guards, state-independent affine backward optical transfers, word concatenation and J=A. Pullback of guard a·y+b≥0 (or >0) through T gives (aA)·x+a·t+b≥0 (or >0). Associativity holds exactly in this restricted representation including the ordered guard list. The test implementation assumes rational inputs and matched dimensions; it is not a hostile-input API or a general predicate solver.

`test_paoha.py`: deterministic seed 20261129, standard library only. 12,598 exact assertions passed, including 300 random triple associativity checks, 600 identities, 300 guard pullbacks, 300 direct sequential geometry, 300 backward radiance and 600 finite affine differential checks; 200 constructed admissible chains and 200 parameter-polynomial checks. 296 random inadmissible observations correctly refused. Counterexamples cover strict/closed boundary, empty domain, partial inverse and irreversible transfer. The two-mirror adapter uses the authenticated upstream `paths.py` to construct guards and compare with its explicit physical marcher. All nine path words, colors and direction basis maps agree. Of 4096 fresh rational directions, 5 exactly on at least one candidate guard boundary were conservatively excluded; 4091 comparisons agree (358 successful paths across all seven nonempty histories). The remaining 3733 directions have no successful target path in either model. This is not an independent audit of the upstream implementation, a full trajectory reconstruction test, or a completeness proof beyond that wedge. The adapter treats all candidate guard equalities as excluded for the comparisons; it does not solve boundary ownership. FOV membership is guaranteed by the test input generation, not encoded as additional guards in the adapter. See RESULTS.json for raw counts. Initial test pass 12024 assertions before the constructive/parameter additions; final count changes also reflect different RNG state in fixture selection.

Run: `python -B test_paoha.py` from this directory. Prior archive SHA256 b592b9c03b96d116c74a8876162359564913c3321341f5650aab0b08d45b92da; all 13 prior manifest entries freshly checked; `upstream_paths.py` exact copy of prior `paths.py` (SHA256 e12d8917fbd9fb2ee806d6c742d783f382127ccfe5d55a08440347349d05be10). No production imports, repository modifications, formal campaign execution, freeze or certification changes. No fresh live baseline scan. Prior protected baseline and locks remain unchanged.

## 8. Next increment

Implement mixed straight/circular boundaries for spherical targets through finite planar apertures, with explicit topology/precedence handling, certified integration and independent derivative controls. Then investigate nonlinear curved-reflection event maps with interval transversality and root isolation; represent a history as a partial map with local differentiability rather than force a global matrix. Benchmark against existing ray/beam tracing and visibility integration. Preserve PAOHA as a provisional research name and document links to established mathematics before any novelty claim.
