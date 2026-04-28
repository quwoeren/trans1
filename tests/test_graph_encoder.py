import torch

from algorithms.hgs_marl.graph_encoder import GraphCommunicationEncoder


def test_graph_encoder_returns_hidden_node_shape_with_edge_features():
    torch.manual_seed(0)
    encoder = GraphCommunicationEncoder(
        node_dim=5,
        hidden_dim=8,
        edge_dim=3,
        num_layers=2,
    )
    node_features = torch.randn(2, 4, 5)
    adjacency = torch.ones(2, 4, 4)
    edge_features = torch.randn(2, 4, 4, 3)

    updated = encoder(node_features, adjacency, edge_features=edge_features)

    assert updated.shape == (2, 4, 8)
    assert torch.isfinite(updated).all()


def test_encoder_does_not_aggregate_non_neighbors():
    torch.manual_seed(1)
    encoder = GraphCommunicationEncoder(node_dim=3, hidden_dim=6, num_layers=1)
    encoder.eval()
    node_features = torch.randn(1, 3, 3)
    changed = node_features.clone()
    changed[:, 2, :] += 100.0
    adjacency = torch.tensor(
        [
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        ]
    )

    baseline = encoder(node_features, adjacency)
    perturbed = encoder(changed, adjacency)

    torch.testing.assert_close(baseline[:, 0, :], perturbed[:, 0, :])


def test_node_mask_blocks_padded_agents_and_zeroes_their_embeddings():
    torch.manual_seed(2)
    encoder = GraphCommunicationEncoder(node_dim=4, hidden_dim=7, num_layers=1)
    node_features = torch.randn(1, 3, 4)
    changed = node_features.clone()
    changed[:, 2, :] += 50.0
    adjacency = torch.ones(1, 3, 3)
    node_mask = torch.tensor([[True, True, False]])

    baseline = encoder(node_features, adjacency, node_mask=node_mask)
    perturbed = encoder(changed, adjacency, node_mask=node_mask)

    torch.testing.assert_close(baseline[:, 0, :], perturbed[:, 0, :])
    assert torch.all(baseline[:, 2, :] == 0.0)


def test_isolated_agents_keep_finite_self_embeddings():
    torch.manual_seed(3)
    encoder = GraphCommunicationEncoder(node_dim=4, hidden_dim=6, num_layers=1)
    node_features = torch.randn(1, 3, 4)
    changed = node_features.clone()
    changed[:, 2, :] += 1.0
    adjacency = torch.zeros(1, 3, 3)

    baseline = encoder(node_features, adjacency)
    perturbed = encoder(changed, adjacency)

    assert torch.isfinite(baseline).all()
    assert not torch.allclose(baseline[:, 2, :], torch.zeros_like(baseline[:, 2, :]))
    assert not torch.allclose(baseline[:, 2, :], perturbed[:, 2, :])


def test_graph_encoder_can_be_imported_for_hgs_marl_policy_use():
    encoder = GraphCommunicationEncoder(node_dim=2, hidden_dim=4)

    assert isinstance(encoder, GraphCommunicationEncoder)
