# nutrition_engine.py - Shell implementation

def generate_meal_plan(budget_per_day: int, diet_type: str, conditions: list, days: int = 7, region: str = "North India") -> dict:
    return {
        "plan": [
            {
                "day": 1,
                "breakfast": {"meal": "Poha with peanuts", "calories": 300, "cost": 15, "recipe_hint": "Soak poha, sauté with mustard seeds, turmeric, and peanuts."},
                "lunch": {"meal": "Moong dal and 2 rotis", "calories": 450, "cost": 25, "recipe_hint": "Boil dal with salt and turmeric, temper with cumin and garlic."},
                "dinner": {"meal": "Vegetable khichdi", "calories": 400, "cost": 30, "recipe_hint": "Cook rice, dal, and seasonal vegetables together."},
                "snacks": {"meal": "Banana", "calories": 105, "cost": 5},
                "total_cost": 75,
                "total_calories": 1255,
                "health_note": "Light and easy to digest."
            }
        ],
        "weekly_cost": 525,
        "avg_daily_calories": 1255,
        "foods_to_avoid": ["Deep fried snacks"],
        "health_tips": ["Stay hydrated", "Eat on time"],
        "grocery_list": [
            {"item": "Poha", "weekly_qty": "500g", "est_cost": 30}
        ]
    }
