from abc import ABC, abstractmethod


class PipelineStage(ABC):
    """
    Shared interface for all MLOps pipeline stages.
    """

    @abstractmethod
    def run(self, *args, **kwargs):
        """
        Execute the pipeline stage.
        """
        pass