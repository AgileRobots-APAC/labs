"""Real Coordinator against test-only ROS services; no hardware/SDK/serial constructors."""
import os, signal, subprocess, time, json
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from controller_manager_msgs.srv import SwitchController,ListControllers,ListHardwareComponents,ListHardwareInterfaces
from controller_manager_msgs.msg import ControllerState,HardwareComponentState,HardwareInterface
from lifecycle_msgs.msg import State
assert os.environ.get('DIANA_ISOLATED_TEST')=='1' and os.environ.get('ROS_DOMAIN_ID')=='232'
rclpy.init();node=Node('mock_manager_contract');out=[]
try:
 for family in ['franka','diana3']:
  ns='/contract_'+family
  state={'controllers':{'ready_controller':'inactive','operating_controller':'inactive'},'reject_stop':False,'last':None,'switches':0}
  def listing(req,res):
   res.controller=[ControllerState(name=n,state=v) for n,v in state['controllers'].items()];return res
  def switching(req,res):
   state['switches']+=1
   if state['reject_stop'] and not req.activate_controllers:res.ok=False;return res
   for n in req.activate_controllers:state['controllers'][n]='active'
   for n in req.deactivate_controllers:state['controllers'][n]='inactive'
   res.ok=True;return res
  def hardware(req,res):
   res.component=[HardwareComponentState(name='FrankaHardwareInterface' if family=='franka' else 'DianaHardwareInterface',
                                       state=State(id=State.PRIMARY_STATE_ACTIVE,label='active'))];return res
  def interfaces(req,res):
   claimed='active' in state['controllers'].values()
   res.command_interfaces=[HardwareInterface(name=f'arm_diana3_joint{i}/effort',is_available=True,is_claimed=claimed) for i in range(1,8)];return res
  services=[node.create_service(t,ns+'/controller_manager/'+name,cb) for t,name,cb in (
      (ListControllers,'list_controllers',listing),(SwitchController,'switch_controller',switching),
      (ListHardwareComponents,'list_hardware_components',hardware),(ListHardwareInterfaces,'list_hardware_interfaces',interfaces))]
  qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
  sub=node.create_subscription(String,ns+'/controller_coordinator/state',lambda msg:state.update(last=msg.data),qos)
  pub=node.create_publisher(String,ns+'/operating_controller/state',qos)
  def spin(sec):
   end=time.monotonic()+sec
   while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.02)
  clients={name:node.create_client(Trigger,ns+'/controller_coordinator/'+name) for name in ('get_ready','start_operating','stop','start_autorecovery')}
  def call(name):
   assert clients[name].wait_for_service(timeout_sec=5)
   f=clients[name].call_async(Trigger.Request());rclpy.spin_until_future_complete(node,f,timeout_sec=5)
   assert f.done() and f.result() is not None;return f.result()
  log=Path('/audit/'+family+'-contract.log').open('w')
  args=['/workspace/src/install/controller_coordinator/lib/controller_coordinator/controller_coordinator_node',
        '--ros-args','-r','__ns:='+ns,'-p','controller_manager_namespace:='+ns+'/controller_manager','-p','service_timeout_ms:=300']
  if family=='diana3':args+=['-p','robot_family:=diana3'] # Franka verifies unchanged default.
  p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
  try:
   assert call('get_ready').success;assert call('start_operating').success
   pub.publish(String(data='FOLLOWING'));spin(.2);assert state['last']=='FOLLOWING'
   if family=='franka':
    before=state['switches'];pub.publish(String(data='ERROR'));spin(.3)
    assert state['last']=='FOLLOWING' and state['switches']==before
    assert call('stop').success;spin(.1);assert state['last']=='IDLE'
    out.append('FRANKA default parameters, READY/FOLLOWING/STOP and ERROR behavior unchanged')
   else:
    state['reject_stop']=True
    assert not call('stop').success
    spin(.15);assert state['last']!='IDLE'
    assert not call('get_ready').success and not call('start_autorecovery').success
    state['reject_stop']=False
    assert call('stop').success;spin(.1);assert state['last']=='IDLE'
    out.append('DIANA failed STOP never acknowledges IDLE; re-arm and recovery blocked until verified stop')
  finally:
   p.send_signal(signal.SIGINT)
   end=time.monotonic()+5
   while p.poll() is None and time.monotonic()<end:spin(.02)
   assert p.poll() is not None,'Coordinator failed to exit';log.close()
  for c in clients.values():node.destroy_client(c)
  for s in services:node.destroy_service(s)
  node.destroy_subscription(sub);node.destroy_publisher(pub)
 Path('/audit/coordinator-contract-results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
finally:node.destroy_node();rclpy.shutdown()
