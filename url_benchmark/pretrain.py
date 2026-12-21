# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import json
import pdb  # pylint: disable=unused-import
import logging
import dataclasses
import typing as tp
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', category=DeprecationWarning)


os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
# if the default egl does not work, you may want to try:
# export MUJOCO_GL=glfw
os.environ['MUJOCO_GL'] = os.environ.get('MUJOCO_GL', 'glfw' if sys.platform == 'darwin' else 'egl')

import hydra
from hydra.core.config_store import ConfigStore
import numpy as np
import torch
import wandb
import omegaconf as omgcf
# from dm_env import specs

from url_benchmark import dmc
from dm_env import specs
from url_benchmark import utils
from url_benchmark import goals as _goals
from url_benchmark.logger import Logger
from url_benchmark.in_memory_replay_buffer import ReplayBuffer
from url_benchmark.video import TrainVideoRecorder, VideoRecorder
from url_benchmark import agent as agents
from url_benchmark.d4rl_benchmark import D4RLReplayBufferBuilder, D4RLWrapper
from url_benchmark.gridworld.env import build_gridworld_task

logger = logging.getLogger(__name__)
torch.backends.cudnn.benchmark = True
# os.environ['WANDB_MODE']='offline'

# from url_benchmark.dmc_benchmark import PRIMAL_TASKS


# # # Config # # #

CONTEXT_DOMAINS = ("antwind",)  # domains whose envs expose a (wind) context


@dataclasses.dataclass
class WindSettings:
    """Wind settings for context domains (antwind), see url_benchmark/custom_dmc_tasks/wind.py
    Only used when the domain is in CONTEXT_DOMAINS.
    """
    split: str = "quadrant_holdout_3"  # key of wind.WIND_SPLITS, training env samples from its train_phase
    # phase sampled by the training env: "train" (eg: 3 quadrants) or "all" (eg: dataset collection
    # with an exploration agent over all winds, folds are then filtered at load time)
    train_phase: str = "train"
    magnitude_range: tp.Optional[tp.Tuple[float, float]] = None  # None: WindConfig default (calibrated)
    observe_wind: bool = False
    # evaluation: one fixed wind per episode, evenly spaced angles within each quadrant
    eval_angles_per_quadrant: int = 3
    eval_magnitude: tp.Optional[float] = None  # None: middle of the magnitude range
    eval_seed_offset: int = 1000  # eval envs must not replay the training wind sequence
    # when loading a replay buffer (offline / anytrain), keep only the episodes whose wind
    # belongs to the "train" phase of the split (eg: drops the held-out quadrant)
    filter_replay_buffer: bool = True


@dataclasses.dataclass
class Config:
    agent: tp.Any
    # misc
    seed: int = 1
    device: str = "cuda"
    # CPU threads used by torch in this process (None: torch default, ie all physical cores).
    # When several runs share a CPU server, set it to cores / concurrent runs (see controllable_agent/cpu_launcher.py)
    num_threads: tp.Optional[int] = None
    save_video: bool = False
    use_tb: bool = False
    use_wandb: bool = False
    use_hiplog: bool = False
    # experiment
    experiment: str = "online"
    # task settings
    task: str = "walker_stand"
    obs_type: str = "states"  # [states, pixels]
    frame_stack: int = 3  # only works if obs_type=pixels
    action_repeat: int = 1  # set to 2 for pixels
    discount: float = 0.99
    future: float = 0.99  # discount of future sampling, future=1 means no future sampling
    goal_space: tp.Optional[str] = None
    append_goal_to_observation: bool = False
    wind: WindSettings = dataclasses.field(default_factory=WindSettings)  # only used for antwind
    # eval
    num_eval_episodes: int = 10
    custom_reward: tp.Optional[str] = None  # activates custom eval if not None
    final_tests: int = 10
    # checkpoint
    snapshot_at: tp.Tuple[int, ...] = (100000, 200000, 500000, 800000, 1000000, 1500000,
                                       2000000, 3000000, 4000000, 5000000, 9000000, 10000000)
    checkpoint_every: int = 100000
    load_model: tp.Optional[str] = None
    # training
    num_seed_frames: int = 4000
    replay_buffer_episodes: int = 5000
    update_encoder: bool = True
    batch_size: int = omgcf.II("agent.batch_size")


@dataclasses.dataclass
class PretrainConfig(Config):
    # mode
    reward_free: bool = True
    # train settings
    num_train_frames: int = 2000010
    # snapshot
    eval_every_frames: int = 10000
    load_replay_buffer: tp.Optional[str] = None
    # replay buffer
    # replay_buffer_num_workers: int = 4
    # nstep: int = omgcf.II("agent.nstep")
    # misc
    save_train_video: bool = False


# loaded as base_pretrain in pretrain.yaml
# we keep the yaml since it's easier to configure plugins from it
ConfigStore.instance().store(name="workspace_config", node=PretrainConfig)


# # # Implem # # #


def make_agent(
    obs_type: str, obs_spec, action_spec, num_expl_steps: int, cfg: omgcf.DictConfig
) -> tp.Union[agents.FBDDPGAgent, agents.DDPGAgent]:
    cfg.obs_type = obs_type
    cfg.obs_shape = obs_spec.shape
    cfg.action_shape = (action_spec.num_values, ) if isinstance(action_spec, specs.DiscreteArray) \
        else action_spec.shape
    cfg.num_expl_steps = num_expl_steps
    return hydra.utils.instantiate(cfg)


C = tp.TypeVar("C", bound=Config)


def _update_legacy_class(obj: tp.Any, classes: tp.Sequence[tp.Type[tp.Any]]) -> tp.Any:
    """Updates a legacy class (eg: agent.FBDDPGAgent) to the new
    class (url_benchmark.agent.FBDDPGAgent)

    Parameters
    ----------
    obj: Any
        Object to update
    classes: Types
        Possible classes to update the object to. If current name is one of the classes
        name, the object class will be remapped to it.
    """
    classes = tuple(classes)
    if not isinstance(obj, classes):
        clss = {x.__name__: x for x in classes}
        cls = clss.get(obj.__class__.__name__, None)
        if cls is not None:
            logger.warning(f"Promoting legacy object {obj.__class__} to {cls}")
            obj.__class__ = cls


def uses_context(agent: tp.Any) -> bool:
    """Whether the agent consumes the environment context (eg: wind) as input"""
    return bool(getattr(agent, "uses_context", False))


def agent_act(agent: tp.Any, time_step: tp.Any, meta: agents.MetaDict, step: int, eval_mode: bool) -> np.ndarray:
    """Calls agent.act, providing the time step context only to agents which use it
    (keeps the exact legacy call for all other agents)
    """
    if uses_context(agent):
        return agent.act(time_step.observation, meta, step, eval_mode=eval_mode,
                         context=getattr(time_step, "context", None))
    return agent.act(time_step.observation, meta, step, eval_mode=eval_mode)


def make_wind_config(settings: tp.Any, phase: str, **kwargs: tp.Any) -> tp.Any:
    """Creates a wind.WindConfig from the workspace WindSettings"""
    from url_benchmark.custom_dmc_tasks import wind as _wind  # lazy: only needed for antwind
    params: tp.Dict[str, tp.Any] = dict(split=settings.split, phase=phase, observe_wind=bool(settings.observe_wind))
    if settings.magnitude_range is not None:
        params["magnitude_range"] = tuple(float(x) for x in settings.magnitude_range)
    params.update(kwargs)
    return _wind.WindConfig(**params)


def wind_contexts_from_array(contexts: np.ndarray) -> tp.List[tp.Any]:
    """Converts context arrays [w cos(theta), w sin(theta), w] into wind.WindContext instances"""
    from url_benchmark.custom_dmc_tasks import wind as _wind
    contexts = np.asarray(contexts, dtype=np.float64).reshape(-1, contexts.shape[-1])
    angles = np.degrees(np.arctan2(contexts[:, 1], contexts[:, 0])) % 360.0
    return [_wind.WindContext(angle_deg=float(a), magnitude=float(m)) for a, m in zip(angles, contexts[:, 2])]


def filter_buffer_to_split(buffer: ReplayBuffer, settings: tp.Any, phase: str = "train") -> ReplayBuffer:
    """Returns a replay buffer with only the episodes whose wind context belongs to the
    given phase of settings.split (eg: the 3 training quadrants for quadrant_holdout_k)
    """
    from url_benchmark.custom_dmc_tasks import wind as _wind
    sampler = _wind.ContextSampler(make_wind_config(settings, phase), seed=0)
    winds = wind_contexts_from_array(buffer.episode_context())
    mask = np.array([sampler.contains(w, phase) for w in winds], dtype=bool)
    quadrants = np.array([_wind.quadrant_of(w.angle_deg) for w in winds])
    logger.warning(f"Filtering replay buffer to phase {phase!r} of split {settings.split!r}: keeping "
                   f"{mask.sum()}/{mask.size} episodes (episodes per quadrant before: "
                   f"{np.bincount(quadrants, minlength=4).tolist()}, after: "
                   f"{np.bincount(quadrants[mask], minlength=4).tolist()})")
    return buffer.subset(mask)


def quadrant_eval_contexts(settings: tp.Any) -> tp.Dict[str, tp.List[tp.Any]]:
    """Fixed evaluation contexts: evenly spaced angles within each quadrant q0..q3
    at a fixed magnitude (middle of the training magnitude range by default)
    """
    from url_benchmark.custom_dmc_tasks import wind as _wind
    magnitude = settings.eval_magnitude
    if magnitude is None:
        lo, hi = make_wind_config(settings, "train").magnitude_range
        magnitude = 0.5 * (lo + hi)
    num = max(1, int(settings.eval_angles_per_quadrant))
    return {f"q{q}": [_wind.WindContext(angle_deg=90.0 * q + 90.0 * (k + 0.5) / num, magnitude=float(magnitude))
                      for k in range(num)] for q in range(4)}


def _init_eval_meta(workspace: "BaseWorkspace", custom_reward: tp.Optional[_goals.BaseReward] = None) -> agents.MetaDict:
    if workspace.domain == "grid":
        assert isinstance(workspace.agent, agents.DiscreteFBAgent)
        return workspace.agent.get_goal_meta(workspace.eval_env.get_goal_obs())
    special = (agents.FBDDPGAgent, agents.SFAgent, agents.SFSVDAgent, agents.APSAgent, agents.NEWAPSAgent, agents.GoalSMAgent, agents.UVFAgent)
    ag = workspace.agent
    _update_legacy_class(ag, special)
    # we need to check against name for legacy reason when reloading old checkpoints
    if not isinstance(ag, special) or not len(workspace.replay_loader):
        return workspace.agent.init_meta()
    if custom_reward is not None:
        try:  # if the custom reward implements a goal, return it
            goal = custom_reward.get_goal(workspace.cfg.goal_space)
            return workspace.agent.get_goal_meta(goal)
        except Exception:  # pylint: disable=broad-except
            pass
        if not isinstance(workspace.agent, agents.SFSVDAgent):
            # we cannot fully type because of the FBBDPG string check :s
            num_steps = workspace.agent.cfg.num_inference_steps  # type: ignore
            obs_list, reward_list, context_list = [], [], []
            batch_size = 0
            with_context = uses_context(workspace.agent)
            while batch_size < num_steps:
                batch = workspace.replay_loader.sample(workspace.cfg.batch_size, custom_reward=custom_reward)
                batch = batch.to(workspace.cfg.device)
                obs_list.append(batch.next_goal if workspace.cfg.goal_space is not None else batch.next_obs)
                reward_list.append(batch.reward)
                if with_context:
                    if batch.context is None:
                        raise RuntimeError("Agent uses context but the replay buffer has none")
                    context_list.append(batch.context)
                batch_size += batch.next_obs.size(0)
            obs, reward = torch.cat(obs_list, 0), torch.cat(reward_list, 0)  # type: ignore
            obs_t, reward_t = obs[:num_steps], reward[:num_steps]
            if with_context:
                context_t = torch.cat(context_list, 0)[:num_steps]  # type: ignore
                return workspace.agent.infer_meta_from_obs_and_rewards(obs_t, reward_t, context=context_t)  # type: ignore
            # phy = workspace.replay_loader._storage["physics"]
            # phy = phy.reshape(-1, phy.shape[-1])
            # back_input = "observation" if workspace.cfg.goal_space is None else "goal"
            # obs = workspace.replay_loader._storage[back_input].reshape(phy.shape[0], -1)  # should have been next obs
            # inds = np.random.choice(phy.shape[0], size=workspace.agent.cfg.num_inference_steps, replace=False)
            # phy, obs = (x[inds, :] for x in (phy, obs))
            # rewards = [[custom_reward.from_physics(p)] for p in phy]
            # obs_t, reward_t = (torch.Tensor(x).float().to(workspace.agent.cfg.device) for x in (obs, rewards))
            return workspace.agent.infer_meta_from_obs_and_rewards(obs_t, reward_t)
        else:
            assert isinstance(workspace.agent, agents.SFSVDAgent)
            obs_list, reward_list, action_list = [], [], []
            batch_size = 0
            while batch_size < workspace.agent.cfg.num_inference_steps:
                batch = workspace.replay_loader.sample(workspace.cfg.batch_size, custom_reward=custom_reward)
                batch = batch.to(workspace.cfg.device)
                obs_list.append(batch.goal if workspace.cfg.goal_space is not None else batch.obs)
                action_list.append(batch.action)
                reward_list.append(batch.reward)
                batch_size += batch.next_obs.size(0)
            obs, reward, action = torch.cat(obs_list, 0), torch.cat(reward_list, 0), torch.cat(action_list, 0)  # type: ignore
            obs_t, reward_t, action_t = obs[:workspace.agent.cfg.num_inference_steps], reward[:workspace.agent.cfg.num_inference_steps],\
                action[:workspace.agent.cfg.num_inference_steps]
            return workspace.agent.infer_meta_from_obs_action_and_rewards(obs_t, action_t, reward_t)

    if workspace.cfg.goal_space is not None:
        funcs = _goals.goals.funcs.get(workspace.cfg.goal_space, {})
        if workspace.cfg.task in funcs:
            g = funcs[workspace.cfg.task]()
            return workspace.agent.get_goal_meta(g)
    return workspace.agent.infer_meta(workspace.replay_loader)


# zero-shot tasks evaluated at the end of training for antwind (custom rewards "antwind_<name>")
ANTWIND_FINAL_TASKS = ("stand", "stay", "run0", "run90", "run180", "run270")


class BaseWorkspace(tp.Generic[C]):
    def __init__(self, cfg: C) -> None:
        self.work_dir = Path.cwd()
        print(f'Workspace: {self.work_dir}')
        print(f'Running code in : {Path(__file__).parent.resolve().absolute()}')
        logger.info(f'Workspace: {self.work_dir}')
        logger.info(f'Running code in : {Path(__file__).parent.resolve().absolute()}')

        self.cfg = cfg
        utils.set_num_threads(cfg.num_threads)
        utils.set_seed_everywhere(cfg.seed)
        if not torch.cuda.is_available():
            if cfg.device != "cpu":
                logger.warning(f"Falling back to cpu as {cfg.device} is not available")
                cfg.device = "cpu"
                cfg.agent.device = "cpu"
        self.device = torch.device(cfg.device)
        # goal_spec: tp.Optional[specs.Array] = None
        # if cfg.goal_space is not None:
        #     g = _goals.goals.funcs[cfg.goal_space][cfg.task]()
        #     goal_spec = specs.Array((len(g),), np.float32, 'goal')

        # create envs
        # task = PRIMAL_TASKS[self.domain]
        task = cfg.task
        if task.startswith('point_mass_maze'):
            self.domain = 'point_mass_maze'
        else:
            self.domain = task.split('_', maxsplit=1)[0]

        self.train_env = self._make_env()
        # for context domains (antwind), eval_envs holds one entry per evaluation split
        # ("train_mix": winds sampled from the train phase, "q0".."q3": fixed winds in each quadrant)
        self.eval_envs: tp.Dict[str, dmc.EnvWrapper] = {}
        self.eval_contexts: tp.Dict[str, tp.List[tp.Any]] = {}
        self.heldout_quadrants: tp.List[int] = []
        self._make_eval_envs()
        # create agent
        self.agent = make_agent(cfg.obs_type,
                                self.train_env.observation_spec(),
                                self.train_env.action_spec(),
                                cfg.num_seed_frames // cfg.action_repeat,
                                cfg.agent)

        # create logger
        self.logger = Logger(self.work_dir,
                             use_tb=cfg.use_tb,
                             use_wandb=cfg.use_wandb,
                             use_hiplog=cfg.use_hiplog)

        if cfg.use_wandb:
            exp_name = '_'.join([
                cfg.experiment, cfg.agent.name, self.domain
            ])
            wandb.init(project="controllable_agent", group=cfg.agent.name, name=exp_name,  # mode="disabled",
                       config=omgcf.OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))  # type: ignore

        if cfg.use_hiplog:
            # record config now that it is filled
            parts = ("snapshot", "_type", "_shape", "num_", "save_", "frame", "device", "use_tb", "use_wandb")
            skipped = [x for x in cfg if any(y in x for y in parts)]  # type: ignore
            self.logger.hiplog.flattened({x: y for x, y in cfg.items() if x not in skipped})  # type: ignore
            self.logger.hiplog(workdir=self.work_dir.stem)
            for rm in ("agent/use_tb", "agent/use_wandb", "agent/device"):
                del self.logger.hiplog._content[rm]
            self.logger.hiplog(observation_size=np.prod(self.train_env.observation_spec().shape))

        # # create replay buffer
        # self._data_specs: tp.List[tp.Any] = [self.train_env.observation_spec(),
        #                                      self.train_env.action_spec(), ]
        if cfg.goal_space is not None:
            if cfg.goal_space not in _goals.goal_spaces.funcs[self.domain]:
                raise ValueError(f"Unregistered goal space {cfg.goal_space} for domain {self.domain}")
        #     g = _goals.goals.funcs[cfg.goal_space][cfg.task]()
        #     self._data_specs.append(specs.Array((len(g),), np.float32, 'goal'))
        # self._data_specs.extend([specs.Array((1,), np.float32, 'reward'),
        #                          specs.Array((1,), np.float32, 'discount')])

        self.replay_loader = ReplayBuffer(max_episodes=cfg.replay_buffer_episodes, discount=cfg.discount, future=cfg.future)

        # # create data storage
        # self.replay_storage = ReplayBufferStorage(data_specs, meta_specs,
        #                                           self.work_dir / 'buffer')
        #
        # # create replay buffer
        # self.replay_loader = make_replay_loader(self.replay_storage,
        #                                         cfg.replay_buffer_size,
        #                                         cfg.batch_size,
        #                                         cfg.replay_buffer_num_workers,
        #                                         False, True, cfg.nstep, cfg.discount)

        # create video recorders
        # cam_id = 2 if 'quadruped' not in self.domain else 1
        # cam_id = 1  # centered on subject
        cam_id = 0 if 'quadruped' not in self.domain else 2

        self.video_recorder = VideoRecorder(self.work_dir if cfg.save_video else None,
                                            camera_id=cam_id, use_wandb=self.cfg.use_wandb)

        self.timer = utils.Timer()
        self.global_step = 0
        self.global_episode = 0
        self.eval_rewards_history: tp.List[float] = []
        self._checkpoint_filepath = self.work_dir / "models" / "latest.pt"
        if self._checkpoint_filepath.exists():
            self.load_checkpoint(self._checkpoint_filepath)
        elif cfg.load_model is not None:
            self.load_checkpoint(cfg.load_model, exclude=["replay_loader"])

        self.reward_cls: tp.Optional[_goals.BaseReward] = None
        if self.cfg.custom_reward == "maze_multi_goal":
            self.reward_cls = self._make_custom_reward(seed=self.cfg.seed)

    @property
    def is_context_domain(self) -> bool:
        return self.domain in CONTEXT_DOMAINS

    def _make_eval_envs(self) -> None:
        """Creates self.eval_env (and self.eval_envs/eval_contexts for context domains)"""
        if not self.is_context_domain:
            self.eval_env = self._make_env()
            return
        from url_benchmark.custom_dmc_tasks import wind as _wind
        settings = self.cfg.wind
        offset = int(settings.eval_seed_offset)
        train_mix = self._make_env(wind_cfg=make_wind_config(settings, "train", seed_offset=offset))
        # one env shared by all quadrants, the wind is forced through set_context
        fixed = self._make_env(wind_cfg=make_wind_config(settings, "all", seed_offset=offset + 1))
        self.eval_env = train_mix  # backward compatibility: in-distribution winds
        self.eval_envs = {"train_mix": train_mix}
        self.eval_contexts = {"train_mix": []}
        sampler = _wind.ContextSampler(make_wind_config(settings, "train"), seed=0)
        self.heldout_quadrants = []
        for key, contexts in quadrant_eval_contexts(settings).items():
            self.eval_envs[key] = fixed
            self.eval_contexts[key] = contexts
            if not any(sampler.contains(c, "train") for c in contexts):
                self.heldout_quadrants.append(int(key[1:]))
        logger.info(f"Wind split {settings.split}: held-out quadrant(s) {self.heldout_quadrants}")

    def filter_replay_buffer(self) -> None:
        """For context domains: restricts the replay buffer to the training winds of the split
        (to be called after loading a dataset, not on checkpoint resume)
        """
        if not self.is_context_domain or not self.cfg.wind.filter_replay_buffer:
            return
        if not len(self.replay_loader) or not self.replay_loader.has_context:
            logger.warning("Cannot filter the replay buffer: it is empty or has no context")
            return
        self.replay_loader = filter_buffer_to_split(self.replay_loader, self.cfg.wind, "train")

    def _make_env(self, wind_cfg: tp.Any = None) -> dmc.EnvWrapper:
        """Creates an environment. For context domains (antwind), wind_cfg is the wind.WindConfig
        to use (defaults to sampling from the train phase of cfg.wind.split)
        """
        cfg = self.cfg
        if self.is_context_domain:
            if wind_cfg is None:
                wind_cfg = make_wind_config(cfg.wind, cfg.wind.train_phase)
            return dmc.make(cfg.task, cfg.obs_type, cfg.frame_stack, cfg.action_repeat, cfg.seed,
                            goal_space=cfg.goal_space, append_goal_to_observation=cfg.append_goal_to_observation,
                            wind=wind_cfg)
        if self.domain == "grid":
            return dmc.EnvWrapper(build_gridworld_task(self.cfg.task.split('_')[1]))
        if self.domain == "d4rl":
            import d4rl  # type: ignore # pylint: disable=unused-import
            import gym
            return dmc.EnvWrapper(D4RLWrapper(gym.make(self.cfg.task.split('_')[1])))
        return dmc.make(cfg.task, cfg.obs_type, cfg.frame_stack, cfg.action_repeat, cfg.seed,
                        goal_space=cfg.goal_space, append_goal_to_observation=cfg.append_goal_to_observation)

    @property
    def global_frame(self) -> int:
        return self.global_step * self.cfg.action_repeat

    def _make_custom_reward(self, seed: int) -> tp.Optional[_goals.BaseReward]:
        """Creates a custom reward function if provided in configuration
        else returns None
        """
        if self.cfg.custom_reward is None:
            return None
        return _goals.get_reward_function(self.cfg.custom_reward, seed)

    def eval_maze_goals(self) -> None:
        if isinstance(self.agent, (agents.SFAgent, agents.SFSVDAgent, agents.NEWAPSAgent)) and len(self.replay_loader) > 0:
            self.agent.precompute_cov(self.replay_loader)
        reward_cls = _goals.MazeMultiGoal()
        rewards = list()
        for g in reward_cls.goals:
            goal_rewards = list()
            goal_distances = list()
            meta = self.agent.get_goal_meta(g)
            for episode in range(self.cfg.num_eval_episodes):
                self.video_recorder.init(self.eval_env, enabled=(episode == 0))
                time_step = self.eval_env.reset()
                episode_reward = 0.0
                while not time_step.last():
                    with torch.no_grad(), utils.eval_mode(self.agent):
                        action = agent_act(self.agent, time_step, meta, 0, eval_mode=True)
                    time_step = self.eval_env.step(action)
                    self.video_recorder.record(self.eval_env)
                    assert isinstance(time_step, dmc.ExtendedGoalTimeStep)
                    step_reward, distance = reward_cls.from_goal(time_step.goal, g)
                    episode_reward += step_reward
                goal_rewards.append(episode_reward)
                goal_distances.append(distance)
                self.video_recorder.save(f'{g}.mp4')
            print(f"goal: {g}, avg_reward: {round(float(np.mean(goal_rewards)), 2)}, avg_distance: {round(float(np.mean(goal_distances)), 5)}")
            rewards.append(float(np.mean(goal_rewards)))
        self.eval_rewards_history.append(float(np.mean(rewards)))
        with self.logger.log_and_dump_ctx(self.global_frame, ty='eval') as log:
            log('episode_reward', self.eval_rewards_history[-1])
            log('step', self.global_step)
            log('episode', self.global_episode)

    def eval(self) -> None:
        if self.is_context_domain:
            self.eval_contexts_splits()
            return
        step, episode = 0, 0
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)
        physics_agg = dmc.PhysicsAggregator()
        rewards: tp.List[float] = []
        normalized_scores: tp.List[float] = []
        meta = _init_eval_meta(self)  # Don't work
        z_correl = 0.0
        is_d4rl_task = self.cfg.task.split('_')[0] == 'd4rl'
        actor_success: tp.List[float] = []
        while eval_until_episode(episode):
            time_step = self.eval_env.reset()
            # create custom reward if need be (if field exists)
            seed = 12 * self.cfg.num_eval_episodes + len(rewards)
            custom_reward = self._make_custom_reward(seed=seed)
            if custom_reward is not None:
                meta = _init_eval_meta(self, custom_reward)
            if self.domain == "grid":
                meta = _init_eval_meta(self)
            total_reward = 0.0
            self.video_recorder.init(self.eval_env, enabled=(episode == 0))
            while not time_step.last():
                with torch.no_grad(), utils.eval_mode(self.agent):
                    action = agent_act(self.agent, time_step, meta, self.global_step, eval_mode=True)
                time_step = self.eval_env.step(action)
                physics_agg.add(self.eval_env)
                self.video_recorder.record(self.eval_env)
                # for legacy reasons, we need to check the name :s
                if isinstance(self.agent, agents.FBDDPGAgent):
                    if self.agent.cfg.additional_metric:
                        z_correl += self.agent.compute_z_correl(time_step, meta)
                        actor_success.extend(self.agent.actor_success)
                if custom_reward is not None:
                    time_step.reward = custom_reward.from_env(self.eval_env)
                total_reward += time_step.reward
                step += 1
            if is_d4rl_task:
                normalized_scores.append(self.eval_env.get_normalized_score(total_reward))
            rewards.append(total_reward)
            episode += 1
            self.video_recorder.save(f'{self.global_frame}.mp4')

        self.eval_rewards_history.append(float(np.mean(rewards)))
        with self.logger.log_and_dump_ctx(self.global_frame, ty='eval') as log:
            if is_d4rl_task:
                log('episode_normalized_score', float(100 * np.mean(normalized_scores)))
            log('episode_reward', self.eval_rewards_history[-1])
            if len(rewards) > 1:
                log('episode_reward#std', float(np.std(rewards)))
            log('episode_length', step * self.cfg.action_repeat / episode)
            log('episode', self.global_episode)
            log('z_correl', z_correl / episode)
            log('step', self.global_step)
            if actor_success:
                log('actor_sucess', float(np.mean(actor_success)))
            if isinstance(self.agent, agents.FBDDPGAgent):
                log('z_norm', np.linalg.norm(meta['z']).item())
            for key, val in physics_agg.dump():
                log(key, val)

    def _run_context_episode(self, env: tp.Any, meta: agents.MetaDict, context: tp.Any,
                             custom_reward: tp.Optional[_goals.BaseReward],
                             physics_agg: dmc.PhysicsAggregator, record: bool) -> tp.Tuple[float, int]:
        env.set_context(context)  # None means sampling from the env WindConfig
        time_step = env.reset()
        total_reward, steps = 0.0, 0
        self.video_recorder.init(env, enabled=record)
        while not time_step.last():
            with torch.no_grad(), utils.eval_mode(self.agent):
                action = agent_act(self.agent, time_step, meta, self.global_step, eval_mode=True)
            time_step = env.step(action)
            physics_agg.add(env)
            self.video_recorder.record(env)
            if custom_reward is not None:
                time_step.reward = custom_reward.from_env(env)
            total_reward += time_step.reward
            steps += 1
        if record:
            self.video_recorder.save(f'{self.global_frame}.mp4')
        return float(total_reward), steps

    def eval_contexts_splits(self) -> tp.Dict[str, float]:
        """Evaluation for context domains (antwind): evaluates the same task (same z) on every
        wind split, num_eval_episodes per split, and logs everything in ONE eval row
        (the CSV header is fixed by the first dumped row).
        Returns the mean reward per split.
        """
        physics_agg = dmc.PhysicsAggregator()
        custom_reward = self._make_custom_reward(seed=12 * self.cfg.num_eval_episodes)
        # rewards are deterministic functions of the physics for antwind tasks,
        # so z is inferred once per evaluation (and not once per episode)
        meta = _init_eval_meta(self, custom_reward)
        split_rewards: tp.Dict[str, tp.List[float]] = {}
        total_steps, total_episodes = 0, 0
        for key, env in self.eval_envs.items():
            contexts = self.eval_contexts.get(key, [])
            rewards = []
            for episode in range(self.cfg.num_eval_episodes):
                context = contexts[episode % len(contexts)] if contexts else None
                reward, steps = self._run_context_episode(env, meta, context, custom_reward, physics_agg,
                                                          record=(key == "train_mix" and not episode))
                rewards.append(reward)
                total_steps += steps
                total_episodes += 1
            split_rewards[key] = rewards
        quadrant_keys = [k for k in split_rewards if k.startswith("q")]
        heldout = [r for k in quadrant_keys if int(k[1:]) in self.heldout_quadrants for r in split_rewards[k]]
        train_q = [r for k in quadrant_keys if int(k[1:]) not in self.heldout_quadrants for r in split_rewards[k]]
        means = {k: float(np.mean(v)) for k, v in split_rewards.items()}
        means["heldout"] = float(np.mean(heldout)) if heldout else float("nan")
        means["train_quadrants"] = float(np.mean(train_q)) if train_q else float("nan")
        self.eval_rewards_history.append(means["train_mix"])
        with self.logger.log_and_dump_ctx(self.global_frame, ty='eval') as log:
            log('episode_reward', means["train_mix"])
            log('episode_reward#std', float(np.std(split_rewards["train_mix"])))
            for key, val in means.items():
                log(f'{key}/episode_reward', val)
            for key, vals in split_rewards.items():
                log(f'{key}/episode_reward#std', float(np.std(vals)))
            log('generalization_gap', means["train_quadrants"] - means["heldout"])
            log('heldout_quadrant', float(self.heldout_quadrants[0]) if self.heldout_quadrants else -1.0)
            log('episode_length', total_steps * self.cfg.action_repeat / max(1, total_episodes))
            log('episode', self.global_episode)
            log('step', self.global_step)
            if isinstance(self.agent, agents.FBDDPGAgent):
                log('z_norm', np.linalg.norm(meta['z']).item())
            for key, val in physics_agg.dump():
                log(key, val)
        return means

    _CHECKPOINTED_KEYS = ('agent', 'global_step', 'global_episode', "replay_loader")

    def save_checkpoint(self, fp: tp.Union[Path, str], exclude: tp.Sequence[str] = ()) -> None:
        logger.info(f"Saving checkpoint to {fp}")
        exclude = list(exclude)
        assert all(x in self._CHECKPOINTED_KEYS for x in exclude)
        fp = Path(fp)
        fp.parent.mkdir(exist_ok=True, parents=True)
        assert isinstance(self.replay_loader, ReplayBuffer), "Is this buffer designed for checkpointing?"
        # this is just a dumb security check to not forget about it
        payload = {k: self.__dict__[k] for k in self._CHECKPOINTED_KEYS if k not in exclude}
        with fp.open('wb') as f:
            torch.save(payload, f, pickle_protocol=4)

    def load_checkpoint(self, fp: tp.Union[Path, str], only: tp.Optional[tp.Sequence[str]] = None, exclude: tp.Sequence[str] = ()) -> None:
        """Reloads a checkpoint or part of it

        Parameters
        ----------
        only: None or sequence of str
            reloads only a specific subset (defaults to all)
        exclude: sequence of str
            does not reload the provided keys
        """
        print(f"loading checkpoint from {fp}")
        fp = Path(fp)
        with fp.open('rb') as f:
            payload = torch.load(f, weights_only=False)  # full pickles (agent + replay buffer), torch>=2.6 defaults to weights_only=True
        _update_legacy_class(payload, (ReplayBuffer,))
        if isinstance(payload, ReplayBuffer):  # compatibility with pure buffers pickles
            payload = {"replay_loader": payload}
        if only is not None:
            only = list(only)
            assert all(x in self._CHECKPOINTED_KEYS for x in only)
            payload = {x: payload[x] for x in only}
        exclude = list(exclude)
        assert all(x in self._CHECKPOINTED_KEYS for x in exclude)
        for x in exclude:
            payload.pop(x, None)
        for name, val in payload.items():
            logger.info("Reloading %s from %s", name, fp)
            if name == "agent":
                self.agent.init_from(val)
            elif name == "replay_loader":
                _update_legacy_class(val, (ReplayBuffer,))
                assert isinstance(val, ReplayBuffer)
                # pylint: disable=protected-access
                # drop unecessary meta which could make a mess
                val._current_episode.clear()  # make sure we can start over
                val._future = self.cfg.future
                val._discount = self.cfg.discount
                val._max_episodes = len(val._storage["discount"])
                self.replay_loader = val
            else:
                assert hasattr(self, name)
                setattr(self, name, val)
                if name == "global_episode":
                    logger.warning(f"Reloaded agent at global episode {self.global_episode}")

    def finalize(self) -> None:
        print("Running final test", flush=True)
        repeat = self.cfg.final_tests
        if not repeat:
            return

        if self.is_context_domain:
            eval_hist = self.eval_rewards_history
            rewards = {}
            self.cfg.num_eval_episodes = repeat
            for name in ANTWIND_FINAL_TASKS:
                task = "_".join([self.domain, name])
                self.cfg.custom_reward = task
                self.eval_rewards_history = []
                means = self.eval_contexts_splits()
                for split, val in means.items():
                    rewards[f"{task}/{split}"] = [val]
            rewards["heldout_quadrants"] = list(self.heldout_quadrants)  # type: ignore
        elif self.cfg.custom_reward == "maze_multi_goal":
            eval_hist = self.eval_rewards_history
            rewards = {}
            self.eval_rewards_history = []
            self.cfg.num_eval_episodes = repeat
            self.eval_maze_goals()
            rewards["rewards"] = self.eval_rewards_history
            self.eval_rewards_history = eval_hist  # restore
        else:
            domain_tasks = {
                "cheetah": ['walk', 'walk_backward', 'run', 'run_backward'],
                "quadruped": ['stand', 'walk', 'run', 'jump'],
                "walker": ['stand', 'walk', 'run', 'flip'],
            }
            if self.domain not in domain_tasks:
                return
            eval_hist = self.eval_rewards_history
            rewards = {}
            for name in domain_tasks[self.domain]:
                task = "_".join([self.domain, name])
                self.cfg.task = task
                self.cfg.custom_reward = task  # for the replay buffer
                self.cfg.seed += 1  # for the sake of avoiding similar seeds
                self.eval_env = self._make_env()
                self.eval_rewards_history = []
                self.cfg.num_eval_episodes = 1
                for _ in range(repeat):
                    self.eval()
                rewards[task] = self.eval_rewards_history
        self.eval_rewards_history = eval_hist  # restore
        with (self.work_dir / "test_rewards.json").open("w") as f:
            json.dump(rewards, f)


class Workspace(BaseWorkspace[PretrainConfig]):
    def __init__(self, cfg: PretrainConfig) -> None:
        super().__init__(cfg)
        self.train_video_recorder = TrainVideoRecorder(self.work_dir if cfg.save_train_video else None,
                                                       camera_id=self.video_recorder.camera_id, use_wandb=self.cfg.use_wandb)
        if not self._checkpoint_filepath.exists():  # don't relay if there is a checkpoint
            if cfg.load_replay_buffer is not None:
                if self.cfg.task.split('_')[0] == "d4rl":
                    d4rl_replay_buffer_builder = D4RLReplayBufferBuilder()
                    self.replay_storage = d4rl_replay_buffer_builder.prepare_replay_buffer_d4rl(self.train_env, self.agent.init_meta(), self.cfg)
                    self.replay_loader = self.replay_storage
                else:
                    self.load_checkpoint(cfg.load_replay_buffer, only=["replay_loader"])
                    self.filter_replay_buffer()

    def _init_meta(self):
        if isinstance(self.agent, agents.GoalTD3Agent) and isinstance(self.reward_cls, _goals.MazeMultiGoal):
            meta = self.agent.init_meta(self.reward_cls)
        elif isinstance(self.agent, agents.GoalSMAgent) and len(self.replay_loader) > 0:
            meta = self.agent.init_meta(self.replay_loader)
        else:
            meta = self.agent.init_meta()
        return meta

    def train(self) -> None:
        # predicates
        train_until_step = utils.Until(self.cfg.num_train_frames,
                                       self.cfg.action_repeat)
        seed_until_step = utils.Until(self.cfg.num_seed_frames,
                                      self.cfg.action_repeat)
        eval_every_step = utils.Every(self.cfg.eval_every_frames,
                                      self.cfg.action_repeat)
        # if self.cfg.custom_reward is not None:
        #     raise NotImplementedError("Custom reward not implemented in pretrain.py train loop (see anytrain.py)")

        episode_step, episode_reward, z_correl = 0, 0.0, 0.0
        time_step = self.train_env.reset()
        meta = self._init_meta()
        self.replay_loader.add(time_step, meta)
        self.train_video_recorder.init(time_step.observation)
        metrics = None
        physics_agg = dmc.PhysicsAggregator()

        while train_until_step(self.global_step):

            if time_step.last():
                self.global_episode += 1
                self.train_video_recorder.save(f'{self.global_frame}.mp4')
                # wait until all the metrics schema is populated
                if metrics is not None:
                    # log stats
                    elapsed_time, total_time = self.timer.reset()
                    episode_frame = episode_step * self.cfg.action_repeat
                    with self.logger.log_and_dump_ctx(self.global_frame,
                                                      ty='train') as log:
                        log('fps', episode_frame / elapsed_time)
                        log('total_time', total_time)
                        log('episode_reward', episode_reward)
                        log('episode_length', episode_frame)
                        log('episode', self.global_episode)
                        log('buffer_size', len(self.replay_loader))
                        log('step', self.global_step)
                        log('z_correl', z_correl)

                        for key, val in physics_agg.dump():
                            log(key, val)
                if self.cfg.use_hiplog and self.logger.hiplog.content:
                    self.logger.hiplog.write()

                # reset env
                time_step = self.train_env.reset()
                meta = self._init_meta()
                self.replay_loader.add(time_step, meta)
                self.train_video_recorder.init(time_step.observation)
                # try to save snapshot
                if self.global_frame in self.cfg.snapshot_at:
                    self.save_checkpoint(self._checkpoint_filepath.with_name(f'snapshot_{self.global_frame}.pt'))
                episode_step = 0
                episode_reward = 0.0
                z_correl = 0.0

            # try to evaluate
            if eval_every_step(self.global_step):
                self.logger.log('eval_total_time', self.timer.total_time(),
                                self.global_frame)
                if self.cfg.custom_reward == "maze_multi_goal":
                    self.eval_maze_goals()
                # elif self.domain == "grid":
                #     self.eval_grid_goals()
                else:
                    self.eval()
            meta = self.agent.update_meta(meta, self.global_step, time_step, finetune=False, replay_loader=self.replay_loader)
            # sample action
            with torch.no_grad(), utils.eval_mode(self.agent):
                action = agent_act(self.agent, time_step, meta, self.global_step, eval_mode=False)

            # try to update the agent
            if not seed_until_step(self.global_step):
                # TODO: reward_free should be handled in the agent update itself !
                # TODO: the commented code below raises incompatible type "Generator[EpisodeBatch[ndarray[Any, Any]], None, None]"; expected "ReplayBuffer"
                # replay = (x.with_no_reward() if self.cfg.reward_free else x for x in self.replay_loader)
                if isinstance(self.agent, agents.GoalTD3Agent) and isinstance(self.reward_cls, _goals.MazeMultiGoal):
                    metrics = self.agent.update(self.replay_loader, self.global_step, self.reward_cls)
                else:
                    metrics = self.agent.update(self.replay_loader, self.global_step)
                self.logger.log_metrics(metrics, self.global_frame, ty='train')

            # take env step
            time_step = self.train_env.step(action)
            physics_agg.add(self.train_env)
            episode_reward += time_step.reward
            self.replay_loader.add(time_step, meta)
            self.train_video_recorder.record(time_step.observation)
            if isinstance(self.agent, agents.FBDDPGAgent):
                z_correl += self.agent.compute_z_correl(time_step, meta)
            episode_step += 1
            self.global_step += 1
            # save checkpoint to reload
            if not self.global_frame % self.cfg.checkpoint_every:
                self.save_checkpoint(self._checkpoint_filepath)
        self.save_checkpoint(self._checkpoint_filepath)  # make sure we save the final checkpoint
        self.finalize()


@hydra.main(config_path='.', config_name='base_config', version_base="1.1")
def main(cfg: omgcf.DictConfig) -> None:
    # we assume cfg is a PretrainConfig (but actually not really)
    workspace = Workspace(cfg)  # type: ignore
    workspace.train()


if __name__ == '__main__':
    main()
