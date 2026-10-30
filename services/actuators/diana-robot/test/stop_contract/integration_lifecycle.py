"""Run only in the documented network-none container with the explicit injected SDK plugin."""
from pathlib import Path
import json, os, signal, subprocess, time, xml.etree.ElementTree as ET
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from controller_manager_msgs.srv import ListControllers, ListHardwareInterfaces

assert os.environ.get('DIANA_ISOLATED_TEST') == '1'
assert os.environ.get('ROS_DOMAIN_ID') == '232'
A=Path('/audit'); processes=[]; results=[]
original=(A/'mock.urdf').read_text()
plugins=[p.text for p in ET.fromstring(original).findall('ros2_control/hardware/plugin')]
assert plugins==['diana_stop_test/InjectedDiana'],plugins
params={'/arm/controller_manager':{'ros__parameters':{
    'robot_description': original,'update_rate':250,
    'joint_follower_controller':{'type':'diana_follower_controllers/JointFollowerController'}}},
    '/arm/joint_follower_controller':{'ros__parameters':{
        'robot_type':'diana3','target_joint_states_topic_name':'follower/gello/joint_states',
        'k_gains':[2.0]*7,'d_gains':[1.0]*7,'k_alpha':0.99,
        'sync_after_activation':False,'relative_gello':True,'expected_gello_frame':'gello/test-device'}}}
(A/'manager.yml').write_text(yaml.safe_dump(params))
rclpy.init()
node=Node('robot_state_publisher',namespace='/arm')
node.declare_parameter('robot_description',original)
pub=node.create_publisher(JointState,'/arm/follower/gello/joint_states',10)
qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
state={'mode':'valid','last':None}
sub=node.create_subscription(String,'/arm/controller_coordinator/state',lambda m:state.update(last=m.data),qos)
def publish():
    if state['mode']=='dropout':return
    m=JointState();m.header.stamp=node.get_clock().now().to_msg();m.header.frame_id='gello/test-device'
    m.name=[f'diana3_joint{i}' for i in range(1,8)];m.position=[10.0]*7
    if state['mode']=='timeout':m.header.stamp.sec-=2
    if state['mode']=='nan':m.position[0]=float('nan')
    if state['mode']=='inf':m.position[0]=float('inf')
    if state['mode']=='order':m.name[0],m.name[1]=m.name[1],m.name[0]
    if state['mode']=='update_error':m.position[0]+=10.0  # actual follower update limit rejection
    pub.publish(m)
timer=node.create_timer(.025,publish)
clients={
 'list':node.create_client(ListControllers,'/arm/controller_manager/list_controllers'),
 'interfaces':node.create_client(ListHardwareInterfaces,'/arm/controller_manager/list_hardware_interfaces'),
 'ready':node.create_client(Trigger,'/arm/controller_coordinator/get_ready'),
 'stop':node.create_client(Trigger,'/arm/controller_coordinator/stop')}
def call(key,request,timeout=6):
    c=clients[key];assert c.wait_for_service(timeout_sec=timeout),key
    f=c.call_async(request);rclpy.spin_until_future_complete(node,f,timeout_sec=timeout)
    assert f.done() and f.result() is not None,key+' response missing';return f.result()
def spin(seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.02)
def controller_state():return {c.name:c.state for c in call('list',ListControllers.Request()).controller}.get('joint_follower_controller')
def wait_controller(expected,timeout=8):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        spin(.05)
        if controller_state()==expected:return
    raise AssertionError('Controller did not become '+expected)
def spawn(args,logname,env=None):
    log=(A/logname).open('w')
    p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    processes.append((p,log));return p
def finish(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGINT)
        try:p.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait();raise
try:
 for case in os.environ.get('DIANA_TEST_CASES','stop,dropout,timeout,nan,inf,order,update_error,read,write,shutdown,shutdown_sigint').split(','):
    state.update(mode='valid',last=None)
    eventpath=A/(case+'-sdk.events');eventpath.write_text('')
    faultpath=A/'sdk-fault';faultpath.write_text('')
    env=os.environ|{'DIANA_TEST_EVENTS':str(eventpath),'DIANA_TEST_FAULT':str(faultpath)}
    manager=spawn(['ros2','run','controller_manager','ros2_control_node','--ros-args','-r','__ns:=/arm','--params-file',str(A/'manager.yml')],case+'-manager.log',env)
    assert clients['list'].wait_for_service(timeout_sec=15),'manager not running'
    # Only this test plugin is allowed. Production Diana/Franka plugin strings were rejected above.
    loader=spawn(['ros2','run','controller_manager','spawner','joint_follower_controller','-c','/arm/controller_manager','--inactive','--param-file',str(A/'manager.yml')],case+'-spawner.log')
    wait_controller('inactive');assert loader.wait(timeout=10)==0
    coordinator=spawn(['/workspace/src/install/controller_coordinator/lib/controller_coordinator/controller_coordinator_node','--ros-args','-r','__ns:=/arm',
       '-p','robot_family:=diana3','-p','ready_controller:=joint_follower_controller',
       '-p','operating_controller:=joint_follower_controller',
       '-p','controller_manager_namespace:=/arm/controller_manager','-p','service_timeout_ms:=1000'],case+'-coordinator.log')
    assert clients['ready'].wait_for_service(timeout_sec=10)
    spin(.3);assert call('ready',Trigger.Request()).success
    wait_controller('active');spin(.15)
    assert 'SDK_MOCK_SESSION_STARTED' in eventpath.read_text()
    start=len(eventpath.read_text().splitlines())
    if case=='stop':assert call('stop',Trigger.Request()).success
    elif case in ('read','write'):faultpath.write_text(case)
    elif case.startswith('shutdown'):
        coordinator.send_signal(signal.SIGINT if case=='shutdown_sigint' else signal.SIGTERM)
        while coordinator.poll() is None:spin(.05)
        assert coordinator.returncode==0,coordinator.returncode
    else:state['mode']=case
    wait_controller('inactive')
    listed=call('list',ListControllers.Request()).controller
    assert all(not c.claimed_interfaces for c in listed if c.name=='joint_follower_controller')
    interfaces=call('interfaces',ListHardwareInterfaces.Request()).command_interfaces
    effort=[i for i in interfaces if i.name.endswith('/effort')]
    assert len(effort)==7 and not any(i.is_claimed for i in effort)
    events=eventpath.read_text().splitlines()[start:]
    assert 'HARDWARE_STOP_REQUESTED' in events,events
    assert events.count('SDK_MOCK_SESSION_RELEASED')==1,events
    if not case.startswith('shutdown'):
        spin(.2);assert state['last']=='IDLE',state
    result={'case':case,'CONTROLLER_INACTIVE':True,'COMMAND_INTERFACES_UNCLAIMED':True,
            'HARDWARE_STOP_REQUESTED':True,'SDK_CONTROL_SESSION_RELEASED':'SDK_MOCK_ONLY'}
    results.append(result);print(json.dumps(result),flush=True)
    finish(coordinator);finish(manager);spin(.2)
    (A/('lifecycle-extra-results.json' if os.environ.get('DIANA_TEST_CASES') else 'lifecycle-results.json')).write_text(json.dumps(results,indent=2))
finally:
 for p,log in reversed(processes):
    finish(p);log.close()
 node.destroy_node();rclpy.shutdown()
