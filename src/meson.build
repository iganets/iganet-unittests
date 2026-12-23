unittest_conf = configuration_data()
unittest_conf.set('IGANET_UNITTESTS_COEFF_TYPE', get_option('coeff_type'))
configure_file(
  input: 'unittest_config.hpp.in',
  output: 'unittest_config.hpp',
  configuration: unittest_conf,
)

unittest_inc = include_directories('.')

test_env = environment()
if torch_libdir != ''
  test_env.prepend('LD_LIBRARY_PATH', torch_libdir)
endif

# One executable per source file. The sources listed second compare against
# BSplineLib reference values.
unittests = [
  'unittest_activation',
  'unittest_blocktensor',
  'unittest_boundary',
  'unittest_bspline_conversion',
  'unittest_bspline_eval_tr',
  'unittest_bspline_properties',
  'unittest_charconv',
  'unittest_collocation',
  'unittest_container',
  'unittest_core',
  'unittest_creator',
  'unittest_dlloader',
  'unittest_dtype',
  'unittest_ezsolver',
  'unittest_fqn',
  'unittest_functionspace',
  'unittest_functionspace_clone',
  'unittest_functionspace_components',
  'unittest_functionspace_hcurl_boundary3',
  'unittest_functionspace_hcurl_eval3',
  'unittest_functionspace_ne_boundary1',
  'unittest_functionspace_ne_boundary2',
  'unittest_functionspace_ne_boundary3',
  'unittest_functionspace_ne_boundary4',
  'unittest_functionspace_ne_eval1',
  'unittest_functionspace_ne_eval2',
  'unittest_functionspace_ne_eval3',
  'unittest_functionspace_ne_eval4',
  'unittest_functionspace_ne_rt_dg_boundary2',
  'unittest_functionspace_ne_rt_dg_boundary3',
  'unittest_functionspace_ne_rt_dg_eval2',
  'unittest_functionspace_ne_rt_dg_eval3',
  'unittest_functionspace_operators1',
  'unittest_functionspace_operators2',
  'unittest_functionspace_operators3',
  'unittest_functionspace_operators4',
  'unittest_functionspace_optimized1',
  'unittest_functionspace_optimized2',
  'unittest_functionspace_optimized3',
  'unittest_functionspace_optimized4',
  'unittest_functionspace_physical1',
  'unittest_functionspace_physical2',
  'unittest_functionspace_physical3',
  'unittest_functionspace_physical4',
  'unittest_functionspace_refine2',
  'unittest_functionspace_refine3',
  'unittest_functionspace_refine4',
  'unittest_functionspace_rt_boundary1',
  'unittest_functionspace_rt_boundary2',
  'unittest_functionspace_rt_boundary3',
  'unittest_functionspace_rt_boundary4',
  'unittest_functionspace_rt_eval1',
  'unittest_functionspace_rt_eval2',
  'unittest_functionspace_rt_eval3',
  'unittest_functionspace_rt_eval4',
  'unittest_functionspace_s_boundary1',
  'unittest_functionspace_s_boundary2',
  'unittest_functionspace_s_boundary3',
  'unittest_functionspace_s_boundary4',
  'unittest_functionspace_s_eval1',
  'unittest_functionspace_s_eval2',
  'unittest_functionspace_s_eval3',
  'unittest_functionspace_s_eval4',
  'unittest_functionspace_tensor',
  'unittest_functionspace_th_boundary1',
  'unittest_functionspace_th_boundary2',
  'unittest_functionspace_th_boundary3',
  'unittest_functionspace_th_boundary4',
  'unittest_functionspace_th_eval1',
  'unittest_functionspace_th_eval2',
  'unittest_functionspace_th_eval3',
  'unittest_functionspace_th_eval4',
  'unittest_functionspace_transform',
  'unittest_generator',
  'unittest_getenv',
  'unittest_gradients',
  'unittest_igabase',
  'unittest_iganet',
  'unittest_igasolver',
  'unittest_index_sequence',
  'unittest_integer_pow',
  'unittest_invalid_inputs',
  'unittest_linalg',
  'unittest_matrix',
  'unittest_memory',
  'unittest_multipatch',
  'unittest_nonuniform_bspline',
  'unittest_nurbs',
  'unittest_optimizer',
  'unittest_options',
  'unittest_patch',
  'unittest_precision',
  'unittest_serialize',
  'unittest_solver',
  'unittest_sysinfo',
  'unittest_tensorarray',
  'unittest_tuple',
  'unittest_uniform_bspline',
  'unittest_uuid',
  'unittest_vslice',
  'unittest_zip',
]

bsplinelib_unittests = [
  'unittest_nonuniform_bspline_eval1',
  'unittest_nonuniform_bspline_eval2',
  'unittest_nonuniform_bspline_eval3',
  'unittest_nonuniform_bspline_eval4',
  'unittest_uniform_bspline_eval1',
  'unittest_uniform_bspline_eval2',
  'unittest_uniform_bspline_eval3',
  'unittest_uniform_bspline_eval4',
]

foreach name : unittests
  exe = executable(
    name,
    name + '.cxx',
    include_directories: unittest_inc,
    dependencies: [iganet_dep, gtest_main_dep],
    cpp_args: unittest_args,
    install: true,
  )
  test(
    name,
    exe,
    suite: ['unittests'],
    protocol: 'gtest',
    env: test_env,
    timeout: 300,
  )
endforeach

foreach name : bsplinelib_unittests
  exe = executable(
    name,
    name + '.cxx',
    include_directories: unittest_inc,
    dependencies: [iganet_dep, gtest_main_dep, bsplinelib_dep],
    cpp_args: unittest_args,
    install: true,
  )
  test(
    name,
    exe,
    suite: ['unittests', 'bsplinelib'],
    protocol: 'gtest',
    env: test_env,
    timeout: 900,
  )
endforeach
