import pytest
import torch
from tensordict import TensorDict

from rsl_rl.algorithms import Distillation
from rsl_rl.modules import StudentTeacher, StudentTeacherCNNRNN, StudentTeacherRecurrent


def make_policy(cnn=False):
    obs = TensorDict({"state": torch.zeros(2, 3)}, batch_size=[2])
    if cnn:
        obs["image"] = torch.randn(2, 1, 8, 8)
        return StudentTeacherCNNRNN(
            obs, {"policy": ["state", "image"], "teacher": ["state"]}, 1,
            student_hidden_dims=[8], teacher_hidden_dims=[8], rnn_hidden_dim=8,
            student_cnn_cfg=dict(output_channels=[4], kernel_size=[3], global_pool="avg"),
        ), obs
    policy = StudentTeacherRecurrent(
        obs, {"policy": ["state"], "teacher": ["state"]}, 1,
        student_hidden_dims=[8], teacher_hidden_dims=[8], rnn_hidden_dim=8,
    )
    return policy, obs


@pytest.mark.parametrize("cnn", [False, True])
def test_recurrent_rollout_order_and_episode_reset(cnn):
    torch.manual_seed(42)
    policy, obs = make_policy(cnn)
    alg = Distillation(policy, gradient_length=2)
    alg.init_storage("distillation", 2, 4, obs, (1,))
    for i in range(4):
        alg.storage.observations["state"][i].fill_(i + 1)
    alg.storage.dones[1, 0] = 1
    seen = []
    states = []

    def record(module, args):
        seen.append(int(args[0][0, 0]))
        if module.hidden_state is not None:
            states.append(module.hidden_state[0].detach().clone())

    policy.memory_s.register_forward_pre_hook(record)
    loss = alg.update()
    assert torch.isfinite(torch.tensor(loss["behavior"]))
    assert seen == [1, 2, 3, 4]
    assert not states[1][:, 0].any()
    assert states[1][:, 1].any()


def test_recurrent_step_replay_rejected():
    policy, _ = make_policy()
    with pytest.raises(ValueError, match="recurrent"):
        Distillation(policy, replay_buffer_size=2)


def test_feedforward_replay_window():
    obs = TensorDict({"state": torch.zeros(2, 3)}, batch_size=[2])
    policy = StudentTeacher(obs, {"policy": ["state"], "teacher": ["state"]}, 1)
    alg = Distillation(policy, gradient_length=2, replay_buffer_size=2)
    alg.init_storage("distillation", 2, 2, obs, (1,))
    for i in range(3):
        alg.storage.observations["state"].fill_(i)
        assert torch.isfinite(torch.tensor(alg.update()["behavior"]))
    assert [int(x["state"][0, 0]) for x, _ in alg.replay_steps] == [1, 1, 2, 2]
