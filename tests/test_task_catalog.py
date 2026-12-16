import unittest
from surgical_sim.tasks.catalog import catalog,family_catalog,source_entry
from surgical_sim.envs import make


class TaskCatalogTests(unittest.TestCase):


    def test_invalid_source_paths_fail(self):
        for source,entry in [('other','surrol.tasks.needle_pick:NeedlePick'),
                             ('dev','surrol.tasks...escape:Task'),('dev','os:system')]:
            with self.assertRaises(ValueError):source_entry(source,entry)


if __name__=='__main__':unittest.main()
