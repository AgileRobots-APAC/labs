from training.application.ports import Recipe
from training.recipes.lerobot import LeRobotRecipe


def build_recipes() -> dict[str, Recipe]:
    return {
        "gr00t": LeRobotRecipe.gr00t(),
        "pi05": LeRobotRecipe.pi05(),
        "molmoact2": LeRobotRecipe.molmoact2(),
    }
