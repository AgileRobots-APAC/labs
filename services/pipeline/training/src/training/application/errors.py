from pydantic import ValidationError


class ApplicationError(Exception):
    pass


class JobNotFound(ApplicationError):
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"job {job_id} not found")


class UnreadableJobRecord(ApplicationError):
    def __init__(self, job_id: str, reason: str) -> None:
        self.job_id = job_id
        super().__init__(f"job {job_id} has a stored record this version cannot read: {reason}")


class StaleJobRecord(ApplicationError):
    def __init__(self, job_id: str, expected: str, stored: str) -> None:
        self.job_id = job_id
        super().__init__(f"job {job_id} is {stored}, not {expected}: another writer changed it since it was read")


class UnknownRecipe(ApplicationError):
    def __init__(self, recipe_id: str) -> None:
        self.recipe_id = recipe_id
        super().__init__(f"unknown recipe {recipe_id}")


class UnknownBackend(ApplicationError):
    def __init__(self, backend: str) -> None:
        self.backend = backend
        super().__init__(f"unknown backend {backend}")


class BackendUnavailable(ApplicationError):
    def __init__(self, backend: str) -> None:
        self.backend = backend
        super().__init__(f"backend {backend!r} is not configured on this deployment")


class SubmissionRefused(ApplicationError):
    def __init__(self, backend: str, reason: str) -> None:
        self.backend = backend
        super().__init__(f"submission to backend {backend!r} is refused: {reason}")


class OutputTaken(ApplicationError):
    def __init__(self, output: str, holder: str) -> None:
        self.output = output
        super().__init__(f"output {output} is taken by {holder}; choose another output")


class InvalidPublicationState(ApplicationError):
    pass


class PreflightError(ApplicationError):
    pass


# No backend job can exist, so the record fails instead of waiting for find_by_job_id to adopt one
class NotSubmitted(ApplicationError):
    pass


class InvalidJobSpec(ApplicationError):
    def __init__(self, error: ValidationError) -> None:
        self.reasons = tuple(
            f"{'.'.join(str(part) for part in issue['loc'])}: {issue['msg'].removeprefix('Value error, ')}".lstrip(": ")
            for issue in error.errors()
        )
        super().__init__("; ".join(self.reasons))


class PublicationDestinationOwned(ApplicationError):
    def __init__(self, destination: str, owner: str) -> None:
        super().__init__(f"destination owned by {owner}: {destination}")


class StockModelUnavailable(ApplicationError):
    pass


class DatasetSourceUnavailable(ApplicationError):
    pass
