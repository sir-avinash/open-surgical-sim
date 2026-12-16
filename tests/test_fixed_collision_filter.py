import unittest
from types import SimpleNamespace
import newton
from surgical_sim.backends.fixed_collision_filter import filter_world_fixed_shapes


class FixedCollisionFilterTests(unittest.TestCase):
    def builder(self):
        # World -> fixed 0 -> fixed 1 -> revolute 2 -> fixed 3.
        # Body 4 is unjointed; body 5 is free to world; 6 has ambiguous parents.
        return SimpleNamespace(joint_child=[0,1,2,3,5,6,6],joint_parent=[-1,0,1,2,-1,0,2],
            joint_type=[newton.JointType.FIXED,newton.JointType.FIXED,newton.JointType.REVOLUTE,
                newton.JointType.FIXED,newton.JointType.FREE,newton.JointType.FIXED,newton.JointType.FIXED],
            shape_body=[-1,0,1,2,3,4,5,6,0],shape_collision_group=[1,1,1,1,1,1,1,1,0])

    def test_only_fixed_world_paths_are_grouped(self):
        b=self.builder();result=filter_world_fixed_shapes(b)
        self.assertEqual(result,{'bodies':[0,1],'shapes':[0,1,2]})
        self.assertEqual(b.shape_collision_group,[-1,-1,-1,1,1,1,1,1,0])
        # Use Newton's own predicate, not a duplicate of its group semantics.
        test=newton.ModelBuilder()._test_group_pair
        for a in range(9):
            for c in range(9):
                expected=a!=8 and c!=8 and not (a in (0,1,2) and c in (0,1,2))
                self.assertEqual(test(b.shape_collision_group[a],b.shape_collision_group[c]),expected)

    def test_custom_group_rejected_without_partial_mutation(self):
        b=self.builder();b.shape_collision_group[4]=2;saved=b.shape_collision_group.copy()
        with self.assertRaises(ValueError):filter_world_fixed_shapes(b)
        self.assertEqual(b.shape_collision_group,saved)

    def test_joint_order_does_not_affect_proof(self):
        b=self.builder()
        for name in ('joint_child','joint_parent','joint_type'):setattr(b,name,list(reversed(getattr(b,name))))
        self.assertEqual(filter_world_fixed_shapes(b)['bodies'],[0,1])

if __name__=='__main__':unittest.main()
