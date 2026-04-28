import numpy as np

from envs.comm_model import compute_communication_graph, compute_pairwise_distances


def test_pairwise_distances_and_range_limited_connectivity():
    positions = [(0, 0), (0, 3), (0, 7)]

    distances = compute_pairwise_distances(positions)
    graph = compute_communication_graph(
        uav_positions=positions,
        comm_radius=3.1,
        packet_loss_prob=0.0,
        seed=1,
    )

    np.testing.assert_allclose(
        distances,
        np.array(
            [
                [0.0, 3.0, 7.0],
                [3.0, 0.0, 4.0],
                [7.0, 4.0, 0.0],
            ]
        ),
    )
    np.testing.assert_array_equal(
        graph.adjacency_matrix,
        np.array(
            [
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, 0],
            ],
            dtype=np.int8,
        ),
    )
    assert graph.connectivity_ratio == 1 / 3


def test_packet_loss_is_deterministic_with_fixed_seed():
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    first = compute_communication_graph(
        uav_positions=positions,
        comm_radius=2.0,
        packet_loss_prob=0.5,
        seed=123,
    )
    second = compute_communication_graph(
        uav_positions=positions,
        comm_radius=2.0,
        packet_loss_prob=0.5,
        seed=123,
    )

    np.testing.assert_array_equal(first.adjacency_matrix, second.adjacency_matrix)
    np.testing.assert_array_equal(first.link_quality_matrix, second.link_quality_matrix)


def test_isolated_uavs_are_counted_correctly():
    graph = compute_communication_graph(
        uav_positions=[(0, 0), (0, 2), (10, 10)],
        comm_radius=2.1,
        packet_loss_prob=0.0,
        seed=5,
    )

    assert graph.num_isolated_uavs == 1
    assert graph.adjacency_matrix[2].sum() == 0


def test_adjacency_matrix_has_zero_diagonal():
    graph = compute_communication_graph(
        uav_positions=[(0, 0), (0, 1), (1, 0)],
        comm_radius=5.0,
        packet_loss_prob=0.0,
        seed=7,
    )

    np.testing.assert_array_equal(np.diag(graph.adjacency_matrix), np.zeros(3))
    np.testing.assert_array_equal(np.diag(graph.link_quality_matrix), np.zeros(3))


def test_obstacle_line_of_sight_blocking_removes_edge():
    obstacle_map = np.zeros((5, 5), dtype=np.bool_)
    obstacle_map[0, 2] = True

    graph = compute_communication_graph(
        uav_positions=[(0, 0), (0, 4)],
        comm_radius=5.0,
        obstacle_map=obstacle_map,
        block_obstacles=True,
        packet_loss_prob=0.0,
        seed=9,
    )

    assert graph.adjacency_matrix[0, 1] == 0
    assert graph.adjacency_matrix[1, 0] == 0
    assert graph.link_quality_matrix[0, 1] == 0.0
    assert graph.num_isolated_uavs == 2
