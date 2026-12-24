"""Collect long-tailed native batches without busy-waiting inside gather."""
from time import perf_counter,sleep
from .refined_transport import ConservativeWorld


class BatchWorld(ConservativeWorld):
    def __init__(self,comm):
        super().__init__(comm)
        self.wait_s=0.

    def _local(self,command,option,part):
        if command=='gem_nested':
            # All ranks take this barrier even on a rejected local contact.
            # The existing gather still decides whether the whole batch failed.
            try:
                return super()._local(command,option,part)
            finally:
                if not getattr(self,'_gem_dynamic_active',False):
                    start=perf_counter()
                    ready=self.comm.Ibarrier()
                    while not ready.Test():
                        sleep(.002)
                    self.wait_s+=perf_counter()-start
        result=super()._local(command,option,part)
        if command=='resources':
            result['batch_wait_s']=self.wait_s
            result['gem_dynamic']=getattr(self,'gem_dynamic_stats',None)
        return result
