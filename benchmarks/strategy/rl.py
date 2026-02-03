"""Replay of saved ECHO-k feature orderings."""

from benchmarks.strategy import MNISTSequencer
import pickle
import os

class BaseRLSequencer(MNISTSequencer):
    """Acquire features in the order saved by ``rollout``.

    With ``mode='debug'``, results are saved to
    ``<run_dir>/debug_runs/results_ckpt_<step>.pkl``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rollout_path = kwargs['rollout_path']
        self.rollouts = pickle.load(open(self.rollout_path, 'rb'))
        if kwargs.get('mode', None) == 'debug':
            parent_dir = os.path.dirname(os.path.dirname(self.rollout_path))
            debug_dir = os.path.join(parent_dir, 'debug_runs')
            os.makedirs(debug_dir, exist_ok=True)
            ckpt_num = os.path.basename(self.rollout_path).split('ckpt_')[1].split('.pkl')[0]
            self.save_path = os.path.join(debug_dir, f'results_ckpt_{ckpt_num}.pkl')

    def query(self) -> int:
        """Return the next feature in the saved order."""
        if not hasattr(self, 'current_rollout_order'):
            current_rollout = self.rollouts[self.current_index]
            self.current_rollout_order = [feat_idx for feat_idx in current_rollout if feat_idx != self.first_feature_index]

        return self.current_rollout_order[len(self.observed_features) - 1]

    def end_current_data_point(self) -> None:
        """Forget the current point's order."""
        if hasattr(self, 'current_rollout_order'):
            del self.current_rollout_order
