"""Exercise the original publisher/mapper with simulated samples; serial construction is forbidden."""
import ast
import importlib
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]/'src/third_party/gello_software/ros2/src/franka_gello_state_publisher'
sys.path.insert(0,str(ROOT))
# Only the transport import is stubbed. Tests never construct a serial driver.
stub=types.ModuleType('franka_gello_state_publisher.dynamixel.driver')
class ForbiddenSerial:
    def __init__(self,*a,**kw):raise AssertionError('Serial constructor forbidden in tests')
stub.DynamixelDriver=ForbiddenSerial
sys.modules[stub.__name__]=stub
hardware=importlib.import_module('franka_gello_state_publisher.gello_hardware')
publisher=importlib.import_module('franka_gello_state_publisher.gello_publisher')

def driver_functions():
    path=ROOT/'franka_gello_state_publisher/dynamixel/driver.py'
    tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DynamixelDriver')
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('get_joints_fresh','_joint_polling_loop')]
    module=ast.Module(body=methods,type_ignores=[]);ast.fix_missing_locations(module)
    ns={'np':np,'time':time};exec(compile(module,str(path),'exec'),ns);return ns

@pytest.mark.parametrize('age',[.25,10.,-.1])
def test_stale_or_future_acquisition_rejected(age):
    d=NS(_is_polling=True,_joint_sample=(np.arange(7),time.monotonic()-age),_pulses_to_rad=lambda x:x)
    with pytest.raises(RuntimeError):driver_functions()['get_joints_fresh'](d)

def test_missing_sample_rejected():
    d=NS(_is_polling=True,_joint_sample=None)
    with pytest.raises(RuntimeError):driver_functions()['get_joints_fresh'](d)

def test_coherent_acquisition_and_copy():
    raw=np.arange(7);stamp=time.monotonic()
    d=NS(_is_polling=True,_joint_sample=(raw,stamp),_pulses_to_rad=lambda x:x)
    q,t=driver_functions()['get_joints_fresh'](d);q[0]=999
    assert raw[0]==0 and t==stamp

def mapper(robot):
    m=hardware.GelloHardware.__new__(hardware.GelloHardware)
    m._robot_type=robot;m._prev_arm_joints_raw=np.zeros(7)
    m._prev_arm_joints=hardware.GelloHardware.MID_JOINT_POSITIONS.copy()
    m._joint_signs=np.array([1,-1,1,-1,1,-1,1]);return m

def test_diana_keeps_signed_increment_beyond_fr3_clipping():
    m=mapper('diana3');a=np.zeros(7);a[0]=4.
    first=m.process_arm_joint_positions(a);a[0]+=.1
    second=m.process_arm_joint_positions(a);assert second[0]-first[0]==pytest.approx(.1)
    a[1]+=.1;third=m.process_arm_joint_positions(a);assert third[1]-second[1]==pytest.approx(-.1)

def test_fr3_exact_original_mapper_results():
    tree=ast.parse((ROOT/'franka_gello_state_publisher/gello_hardware.py').read_text())
    # Independent original formula: original absolute behavior and clipping stay identical.
    m=mapper('fr3');prev=m._prev_arm_joints.copy();rawprev=np.zeros(7)
    for x in (0.1,4.,4.1,-5.):
        raw=np.full(7,x);prev=prev+(raw-rawprev)*m._joint_signs;rawprev=raw.copy()
        expected=np.clip(prev,m.JOINT_POSITION_LIMITS[:,0],m.JOINT_POSITION_LIMITS[:,1])
        np.testing.assert_array_equal(m.process_arm_joint_positions(raw),expected)

def test_offsets_only_applied_by_original_normalization():
    raw=np.array([1.,2.,3.,4.,5.,6.,7.]);off=np.full(7,.4);sign=np.array([1,-1,1,-1,1,-1,1])
    start=hardware.GelloHardware.normalize_joint_positions(raw,off,sign)
    m=mapper('diana3');m._prev_arm_joints_raw=raw.copy();m._prev_arm_joints=start.copy();m._joint_signs=sign
    out=m.process_arm_joint_positions(raw+.1)
    np.testing.assert_allclose(out-start,sign*.1)

def fake_publisher(robot='diana3'):
    from rclpy.time import Time
    h=NS(sample_monotonic=time.monotonic()-.05,get_joint_and_gripper_positions=lambda:(np.zeros(7),0.))
    clock=NS(now=lambda:Time(seconds=100.))
    return NS(robot_type=robot,expected_device='test-device',_last_sample_monotonic=None,gello_hardware=h,
              get_clock=lambda:clock,arm_joint_publisher=Mock(),gripper_joint_publisher=Mock())

def test_original_publisher_diana_names_device_stamp_and_no_gripper():
    p=fake_publisher();publisher.GelloPublisher.publish_joint_jog(p)
    msg=p.arm_joint_publisher.publish.call_args.args[0]
    assert msg.name==[f'diana3_joint{i}' for i in range(1,8)] and msg.header.frame_id=='gello/test-device'
    assert msg.header.stamp.sec==99 and 900_000_000<msg.header.stamp.nanosec<1_000_000_000
    p.gripper_joint_publisher.publish.assert_not_called()
    publisher.GelloPublisher.publish_joint_jog(p);assert p.arm_joint_publisher.publish.call_count==1

def test_publisher_acquisition_loss_does_not_republish_cache():
    p=fake_publisher();p.gello_hardware.get_joint_and_gripper_positions=Mock(side_effect=RuntimeError('stale'))
    publisher.GelloPublisher.publish_joint_jog(p);p.arm_joint_publisher.publish.assert_not_called()

def test_fr3_publisher_default_message_semantics():
    p=fake_publisher('fr3');publisher.GelloPublisher.publish_joint_jog(p)
    msg=p.arm_joint_publisher.publish.call_args.args[0]
    assert msg.name==[f'fr3_joint{i}' for i in range(1,8)] and msg.header.frame_id=='fr3_link0'
    assert msg.header.stamp.sec==100;p.gripper_joint_publisher.publish.assert_called_once()

@pytest.mark.parametrize('fault',['wrong_device','wrong_model','axes','gripper','unstable_port'])
def test_invalid_configuration_rejected_before_serial_or_hardware_init(monkeypatch,fault):
    values={'robot_type':'diana3','expected_gello_name':'test-device'}
    cfg={'gello_name':'test-device','com_port':'/dev/serial/by-id/test-device','num_arm_joints':7,'gripper':False}
    if fault=='wrong_device':cfg['gello_name']='other-device'
    if fault=='wrong_model':values['robot_type']='other-robot'
    if fault=='axes':cfg['num_arm_joints']=6
    if fault=='gripper':cfg['gripper']=True
    if fault=='unstable_port':cfg['com_port']='/dev/ttyUSB0'
    monkeypatch.setattr(publisher.Node,'__init__',lambda *a,**kw:None)
    monkeypatch.setattr(publisher.GelloPublisher,'declare_parameter',lambda self,n,default:NS(value=values.get(n,default)))
    monkeypatch.setattr(publisher.GelloPublisher,'_setup_hardware_parameters',lambda self:cfg)
    with pytest.raises(ValueError):publisher.GelloPublisher()

def test_existing_launch_defaults_and_explicit_diana_parameter_forwarding(monkeypatch):
    import importlib.util
    spec=importlib.util.spec_from_file_location('gello_launch_under_test',ROOT/'launch/main.launch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg={'namespace':'arm/leader','com_port':'test-device','num_arm_joints':7,
         'joint_signs':[1]*7,'gripper':False,'gripper_range_rad':[0.,0.],
         'assembly_offsets':[0.]*7,'dynamixel_kp_p':[0]*7,'dynamixel_kp_i':[0]*7,
         'dynamixel_kp_d':[0]*7,'dynamixel_goal_position':[0.]*7,'dynamixel_torque_enable':[0]*7}
    monkeypatch.setattr(module,'LaunchConfiguration',lambda _:NS(perform=lambda _: 'example.yaml'))
    monkeypatch.setattr(module,'FindPackageShare',lambda _:NS(perform=lambda _: '/unused'))
    monkeypatch.setattr(module,'Node',lambda **kw:kw)
    for options,expected in (({},'fr3'),({'robot_type':'diana3','expected_gello_name':'test-device'},'diana3')):
        monkeypatch.setattr(module,'load_yaml',lambda _: {'test-device':cfg|options})
        node=module.generate_robot_nodes(None)[0]
        params={k:v for item in node['parameters'] for k,v in item.items()}
        assert params['robot_type']==expected
        assert params['expected_gello_name']==options.get('expected_gello_name','')
