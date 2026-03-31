import google.protobuf as p
import inspect
print('file:', p.__file__)
print('version:', getattr(p, '__version__', None))
print('has runtime_version?:', 'runtime_version' in dir(p))
print('available attrs:', [a for a in dir(p) if 'runtime' in a or 'version' in a])
print('\nmodule source head:\n')
src = inspect.getsource(p)
print('\n'.join(src.splitlines()[:200]))
