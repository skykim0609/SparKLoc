from argparse import ArgumentParser, Namespace
import json

def json_to_namespace(json_data: dict)->Namespace:
    """Converts a JSON object to an argparse.Namespace.

    Args:
        json_data: The JSON object to convert.

    Returns:
        An argparse.Namespace object containing the JSON data.
    """
    args = Namespace()
    for key, value in json_data.items():
        if isinstance(value, dict):
            args.__dict__[key] = json_to_namespace(value)
        else:
            args.__dict__[key] = value
    return args

def namespace_to_json(args: Namespace, fname: str):
    json_dict = {}
    f = open(fname, 'w')
    for key, val in args.__dict__.items():
        if isinstance(val, Namespace) or isinstance(val, GroupParams):
            json_dict[key] = vars(val)
        else:
            json_dict[key] = val
    json.dump(json_dict, f, indent=2)

class GroupParams:
    def __repr__(self):
        return self.__dict__.__repr__()

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        for arg_name in vars(self):
            if arg_name not in vars(group):
                setattr(group, arg_name, getattr(self, arg_name))
        return group