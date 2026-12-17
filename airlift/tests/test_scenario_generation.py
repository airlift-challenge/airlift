import warnings

from airlift.envs import StaticCargoGenerator
from airlift.evaluators.utils import ScenarioInfo, generate_scenario
from airlift.tests.util import generate_environment, handmade_environment


def small_scenario():
    return ScenarioInfo(testnum=0, levelnum=0,
                        env=generate_environment(num_of_airports=6, num_of_agents=2, processing_time=2,
                                                 cargo_generator=StaticCargoGenerator(3), max_cycles=600))


def test_baseline_only_generation_returns_metadata(tmp_path):
    # This used to hit a NameError (the random-vs-baseline comparison referenced the
    # random run), which the catch-all handler turned into a silently missing scenario.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Exception processing")  # swallowed exceptions
        header, row = generate_scenario(small_scenario(), tmp_path, env_seed=5, solution_seed=6,
                                        run_random=False, run_baseline=True)
    assert row is not None
    fields = dict(zip(header, row))
    assert fields["baseline_solution_seed"] == 6
    assert not any(name.startswith("random_") for name in header)
    assert (tmp_path / "Test_0" / "Level_0.pkl").exists()


def test_result_filter_can_be_disabled(tmp_path):
    # With the filter off, a scenario is kept whatever the two policies scored.
    header, row = generate_scenario(small_scenario(), tmp_path, env_seed=5, solution_seed=6,
                                    discard_if_random_not_worse=False)
    fields = dict(zip(header, row))
    assert "random_score" in fields and "baseline_score" in fields
    assert (tmp_path / "Test_0" / "Level_0.pkl").exists()


def test_routes_without_a_malfunction_generator_do_not_share_one():
    env_a = handmade_environment(3, [(1, 2, 4), (2, 3, 4)], [(0, 1, 3, 1, 100, 200)], planes=[(1, 0)])
    env_b = handmade_environment(3, [(1, 2, 4), (2, 3, 4)], [(0, 1, 3, 1, 100, 200)], planes=[(1, 0)])
    env_a.reset(seed=1)
    env_b.reset(seed=1)
    generators = [d["mal"].malfunction_generator
                  for env in (env_a, env_b)
                  for graph in env.routemap.graph.values()
                  for _, _, d in graph.edges(data=True)]
    # Two directions of a route share one handler; different routes and environments do not.
    assert len({id(g) for g in generators}) == 4
