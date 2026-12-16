"""Check scalar CUDA device helpers and substitute only validated numeric IR."""
import re


_PREFIX = re.compile(r'\s*__device__\s+(?:(?:__forceinline__|inline)\s+)?'
                     r'(float\s+[A-Za-z_]\w*\s*\([^(){};]+\)\s*\{[^{}]+\})', re.ASCII)


def split(source):
    units=[]
    while match:=_PREFIX.match(source):
        units.append(match[1])
        if len(units)>8:
            raise ValueError("Excessive device helpers")
        source=source[match.end():]
    return units,source


def definitions(ast,parser,units,reserved,math):
    """Reject nonlocal names and side effects, even in unused definitions."""
    table={}
    for unit in units:
        if re.search(r'[^\w\s.{}(),;=+*/<>?:-]|/[*\/]',unit,re.ASCII):
            raise ValueError("Unsupported device function syntax")
        tree=parser.parse(unit)
        fn,=tree.ext
        name=fn.decl.name
        params=fn.decl.type.args.params
        if (name in reserved or name in table or not 1<=len(params)<=4 or fn.param_decls
                or not isinstance(fn.decl.type.type,ast.TypeDecl)):
            raise ValueError("Bad helper signature")
        names=[]
        for p in params:
            if (not isinstance(p,ast.Decl) or p.storage or p.init or p.funcspec or p.align
                    or not p.name or p.name in names or p.name in reserved or p.name in table
                    or p.name==name or p.quals not in ([],['const'])
                    or not isinstance(p.type,ast.TypeDecl) or p.type.type.names!=['float']):
                raise ValueError("Expected plain float arguments")
            names.append(p.name)
        result,=fn.body.block_items
        if not isinstance(result,ast.Return):
            raise ValueError("Expected one return expression")
        def validate(node):
            if isinstance(node,ast.ID):
                if node.name not in names:
                    raise ValueError("Nonlocal helper value")
            elif isinstance(node,ast.FuncCall):
                if not isinstance(node.name,ast.ID) or node.name.name not in (table.keys()|math.keys()):
                    raise ValueError("Unknown or recursive device call")
                for child in node.args.exprs:
                    validate(child)
            elif isinstance(node,(ast.Constant,ast.UnaryOp,ast.BinaryOp,ast.TernaryOp)):
                for _,child in node.children():
                    validate(child)
            else:
                raise ValueError("Unsupported device expression")
        validate(result.expr)
        table[name]=(tuple(names),result.expr)
    return table
