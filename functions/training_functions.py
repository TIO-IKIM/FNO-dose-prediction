
def parse_cut_area(value):
    # Handle the string "None"
    if value is None or str(value).lower() == "none":
        return None
    # If it's already a list (from config), just return it
    if isinstance(value, list):
        return value
