"""One short-lived process per submission, called ONLY by the SRT grader."""
import ast,builtins,json,resource,signal,sys,os

def run():
    if not __debug__ or os.environ.get('LOCALBENCH_SANDBOX')!='1' or os.environ.get('SANDBOX_RUNTIME')!='1':
        raise RuntimeError('Judge requires the SRT CPU launcher')
    resource.setrlimit(resource.RLIMIT_CPU,(2,3));signal.alarm(4)
    ticks=0
    def budget(frame,event,arg):
        nonlocal ticks
        ticks+=1
        if ticks%250==0 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)>128*1024**2:raise MemoryError
        return budget
    sys.settrace(budget)
    limits='range len enumerate zip sorted reversed list tuple set dict sum min max abs all any int str bool float divmod round next iter'.split()
    methods='append pop remove extend get setdefault items keys values update sort reverse count index add discard union intersection difference copy join split strip lower upper startswith endswith insert clear'.split()
    source,cases=json.load(sys.stdin);assert len(source)<=16000
    tree=ast.parse(source);assert len(tree.body)==1
    f=tree.body[0];assert isinstance(f,ast.FunctionDef) and f.name=='solve' and not f.decorator_list and not f.returns and not getattr(f,'type_params',[])
    assert not (f.args.defaults or f.args.kwonlyargs or f.args.vararg or f.args.kwarg or f.args.posonlyargs) and len(f.args.args)==1
    allowed='Module FunctionDef arguments arg Return Assign AugAssign If For While Break Continue Pass Expr List Tuple Dict Set Subscript Slice Attribute Load Store Del Delete BinOp UnaryOp BoolOp Compare IfExp Call keyword Constant Name ListComp DictComp SetComp GeneratorExp comprehension Add Sub Mult Div FloorDiv Mod USub UAdd Invert And Or Not Eq NotEq Lt LtE Gt GtE In NotIn Is IsNot BitAnd BitOr BitXor'.split()
    for node in ast.walk(tree):
        assert type(node).__name__ in allowed
        if isinstance(node,ast.FunctionDef):assert node is f
        if isinstance(node,ast.arg):assert not node.annotation
        if isinstance(node,ast.Attribute):assert node.attr in methods and isinstance(node.ctx,ast.Load)
        if isinstance(node,ast.Name):assert not node.id.startswith('__') and node.id!='solve'
        if isinstance(node,ast.Call):assert isinstance(node.func,ast.Attribute) or isinstance(node.func,ast.Name) and node.func.id in limits
        if isinstance(node,ast.Constant) and type(node.value)==int:assert abs(node.value)<10**15
    env={'__builtins__':{name:getattr(builtins,name) for name in limits}}
    exec(compile(tree,'candidate','exec'),env)
    for x,want in cases:
        got=env['solve'](x)
        if type(got)!=type(want) or got!=want:return 1
    return 0
if __name__=='__main__':
    if not __debug__ or (os.environ.get('LOCALBENCH_SANDBOX')!='1' or os.environ.get('SANDBOX_RUNTIME')!='1'):sys.exit(2)
    try:code=run()
    except MemoryError:code=3
    except BaseException:code=2
    sys.exit(code)
