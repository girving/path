import Testing
@testable import FractalGeometry

@Test func mtMatchesNumpy() {
  // numpy: np.random.seed(184811); np.random.uniform(0,1,size=3)
  var r = MT19937(seed: 184811)
  let expected = [0.4243826351331792, 0.1385526537284144, 0.8192634423006662]
  for e in expected { #expect(r.uniform() == e) }
}
