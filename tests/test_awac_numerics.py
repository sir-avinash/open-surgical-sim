import unittest
import numpy as np
import torch
from surgical_sim.learning import make_agent
from tests.learning_helpers import toy_env


class AWACNumericsTests(unittest.TestCase):
    def agent(self, **kw):
        torch.manual_seed(7)
        return make_agent('AWAC',toy_env(),hidden_dim=32,offline_steps=0,**kw)

    def test_default_source_path_is_unchanged(self):
        self.assertEqual(type(self.agent()).__name__,'AWAC')

    def test_endpoint_update_is_finite_and_changes_parameters(self):
        agent=self.agent(awac_log_prob_epsilon=1e-6)
        before={k:v.clone() for k,v in agent.actor.state_dict().items()}
        action=torch.tensor([[-1.,1.,0.,-.5,.5],[0.,.1,-.1,.2,-.2]]*2)
        original=action.clone()
        metrics=agent.update_actor(torch.zeros(4,10),action)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertTrue(any(not torch.equal(before[k],v) for k,v in agent.actor.state_dict().items()))
        torch.testing.assert_close(action,original,rtol=0,atol=0)
        self.assertEqual(agent.source_config.awac_log_prob_epsilon,1e-6)

    def test_invalid_epsilon_and_outside_actions_rejected(self):
        for epsilon in (0,1e-12,1,float('nan')):
            with self.subTest(epsilon=epsilon),self.assertRaises(ValueError):self.agent(awac_log_prob_epsilon=epsilon)
        agent=self.agent(awac_log_prob_epsilon=1e-6)
        for value in (1.1,float('nan')):
            with self.subTest(value=value),self.assertRaises(ValueError):
                agent.update_actor(torch.zeros(4,10),torch.full((4,5),value))


class AWACCheckpointIdentityTests(unittest.TestCase):
    def test_factory_resolves_explicit_adapter_and_rejects_silent_mismatch(self):
        from surgical_sim.learning.checkpoint import FORMAT,factory_configuration
        state={'format':FORMAT,'algorithm':'InteriorLikelihoodAWAC','config':
               {'name':'AWAC','device':'cpu','awac_log_prob_epsilon':1e-6}}
        self.assertEqual(factory_configuration(state),('AWAC',{'awac_log_prob_epsilon':1e-6}))
        with self.assertRaises(ValueError):factory_configuration({**state,'algorithm':'AWAC'})
        plain={'format':FORMAT,'algorithm':'AWAC','config':{'name':'AWAC','device':'cpu'}}
        self.assertEqual(factory_configuration(plain),('AWAC',{}))
        with self.assertRaises(ValueError):factory_configuration({**plain,'algorithm':'InteriorLikelihoodAWAC'})
