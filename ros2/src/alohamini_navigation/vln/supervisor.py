"""Monitor an operator-confirmed autonomous run; the controller owns every velocity."""
import sys
import argparse,json,math,os,signal,subprocess,time
from pathlib import Path
from collections import OrderedDict
from alohamini.navigation.rgb_navigation import LiftHistory, PoseHistory
from alohamini.navigation.state import Pose
C='/alohamini_local_controller/'


def target_range(target, target_id, now_ns, max_age):
    distance = target.get('bumper_clearance_m')
    observed = target.get('observed_ns')
    if (target_id and target.get('target_id') == target_id and target.get('source') == 'measured_metric'
            and target.get('target_confirmed') is True and type(observed) is int
            and 0 <= now_ns-observed < max_age*1e9 and type(distance) in (int,float)
            and math.isfinite(distance) and distance >= 0):
        return distance
    return None


def completion(decision, distance, wheel, control, chair, *, follow=False):
    if follow:
        return None
    if (math.hypot(*wheel[:2]) > control['still_linear_m_s']
            or abs(wheel[2]) > control['still_angular_rad_s']):
        return None
    if decision.get('state') == 'ARRIVED' and distance is not None and distance <= control['arrival_distance_m']:
        return 'metric_arrival'
    # REOBSERVE follows the controller's debounced STOP and measured standstill.
    # A far, visible metric target retains the controller's existing reobserve/replan path.
    if (not chair and distance is None and decision.get('stop_source') == 'model_stop'
            and decision.get('state') == 'REOBSERVE' and decision.get('reason') == 'arrival_evidence_missing_or_invalid'):
        return 'model_stop'
    return None


def main():
    import rclpy
    from alohamini_navigation.map_session import call
    from alohamini_navigation.processes import close
    from geometry_msgs.msg import Twist,TwistStamped
    from std_msgs.msg import Bool,String
    from diagnostic_msgs.msg import DiagnosticArray
    from sensor_msgs.msg import CompressedImage, JointState
    from std_srvs.srv import SetBool
    from rclpy.qos import qos_profile_sensor_data
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--chair',action='store_true')
    mode.add_argument('--follow',action='store_true')
    active=p.add_mutually_exclusive_group()
    active.add_argument('--operator-confirmed',action='store_true')
    active.add_argument('--dry-run',action='store_true')
    p.add_argument('--observe-only-graph',action='store_true')
    a=p.parse_args()
    if not __debug__ or os.environ.get('ROS_DOMAIN_ID') in (None,'','0') or os.environ.get('ROS_LOCALHOST_ONLY')!='1':
        raise RuntimeError('requires normal Python execution in an isolated loopback ROS domain')
    from alohamini.navigation.configuration import required_cameras
    from alohamini.navigation.state import load_config

    cfg = load_config(os.environ["ALOHAMINI_VLN_CONFIG"])
    cameras = required_cameras(cfg["cameras"])
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    f=(a.out/'events.jsonl').open('w',buffering=1)
    def log(topic,data):f.write(json.dumps(dict(t=time.time_ns(),topic=topic,data=data))+'\n')
    rclpy.init();n=rclpy.create_node('alohamini_vln_supervisor')
    d={};diag={};hw={};images={};wheel=[0,0,0];seen={};vel=[0,0,0]
    course = None
    if a.chair:
        from alohamini_navigation.examples.chair_detour import ChairDetour
        course = ChairDetour()
    history=PoseHistory(); lift=LiftHistory()
    target_id=os.environ.get('ALOHAMINI_VLN_TARGET_ID','')
    def stamp_ns(msg):
        return msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
    def decision(msg):
        d.clear();d.update(json.loads(msg.data));seen['decision']=time.monotonic();log('decision',d)
        if course:
            course.observe(seen["decision"],d)
    def feedback(msg):
        if msg.header.frame_id!='base_link' or not 0<=time.time_ns()-stamp_ns(msg)<cfg['control']['feedback_age_s']*1e9:return
        if not all(math.isfinite(v) for v in (msg.twist.linear.x,msg.twist.linear.y,msg.twist.angular.z)):return
        seen['wheel']=time.monotonic();wheel[:]=[msg.twist.linear.x,msg.twist.linear.y,msg.twist.angular.z]
        log('wheel',[msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,*wheel])
    def cmd(msg):
        vel[:]=[msg.linear.x,msg.linear.y,msg.angular.z];log('cmd',vel)
    def health(msg):
        for s in msg.status:
            vals={v.key:v.value for v in s.values}
            if s.name=='AlohaMini Host state bridge' and 'command_enabled' in vals:
                diag.clear();diag.update(vals,level=int.from_bytes(s.level,'little') if isinstance(s.level,bytes) else int(s.level))
                seen['diag']=time.monotonic()
    def pose(msg):
        hw.update(json.loads(msg.data))
        history.push(hw['stamp_ns']*1e-9,Pose(hw['x'],hw['y'],hw['yaw']),hw['epoch'])
    n.create_subscription(String,C+'decision',decision,10);n.create_subscription(String,C+'capture_pose',pose,qos_profile_sensor_data)
    n.create_subscription(TwistStamped,'/alohamini/base_velocity',feedback,qos_profile_sensor_data)
    n.create_subscription(Twist,'/cmd_vel',cmd,10);n.create_subscription(DiagnosticArray,'/diagnostics',health,5)
    def camera(msg,name):
        age=(time.time_ns()-stamp_ns(msg))*1e-9
        if len(msg.data) and 0<=age<.45:
            images[name]=bytes(msg.data)
            seen[name]=time.monotonic()-age
    def joints(msg):
        lift.push_joint_state(stamp_ns(msg)*1e-9,msg.name,msg.position)
    n.create_subscription(JointState,'/joint_states',joints,qos_profile_sensor_data)
    for cam in cameras:
        n.create_subscription(CompressedImage,'/alohamini/cameras/'+cam+'/image_raw/compressed',lambda m,k=cam:camera(m,k),qos_profile_sensor_data)
    estop=n.create_publisher(Bool,C+'estop',10)
    target={}
    def observe(m):
        target.clear();target.update(json.loads(m.data));log('arrival',target)
    n.create_subscription(String,C+'arrival',observe,10)
    n.create_subscription(Bool,C+'stop',lambda m:log('stop_topic',m.data),10)
    from nav_msgs.msg import OccupancyGrid
    from alohamini.navigation.obstacles import Grid
    import numpy as np
    if a.follow != cfg["control"]["continuous_follow"] or (a.follow and target_id):
        raise ValueError("monitor follow mode must match the controller and use no color target")
    maps={}; seen['grid']=0
    witnesses_by_stamp=OrderedDict()
    def witness(m):
        sources=n.get_publishers_info_by_topic(C+'target_cell_witnesses')
        if len(sources)!=1 or sources[0].node_name!='rgb_grid_node':
            witnesses_by_stamp.clear()
            return
        data=json.loads(m.data)
        if data.get('target_id')!=target_id or data.get('frame')!='odom':
            return
        # MapMetaData.resolution is a ROS float32; JSON preserves Python's double.
        key=(data['epoch'],data['stamp_ns'],tuple(data['origin']),float(np.float32(data['resolution'])))
        witnesses_by_stamp[key]=data['target_only_cells']
        while len(witnesses_by_stamp)>32:
            witnesses_by_stamp.popitem(last=False)
    if course:n.create_subscription(String,C+'target_cell_witnesses',witness,10)
    def grid(m):
        if m.header.frame_id!='odom' or not 0<=time.time_ns()-stamp_ns(m)<cfg['control']['map_ttl_s']*1e9:return
        cells=np.array(m.data).reshape(m.info.height,m.info.width)
        yy,xx=np.where(cells==100)
        origin=(m.info.origin.position.x,m.info.origin.position.y)
        maps['stamp_ns']=m.header.stamp.sec*10**9+m.header.stamp.nanosec
        maps.update(grid=Grid(0,'measured_metric','odom',m.info.resolution,origin,{(int(x),int(y)):100 for x,y in zip(xx,yy)}),
                    xy=np.column_stack((origin[0]+(xx+.5)*m.info.resolution,origin[1]+(yy+.5)*m.info.resolution)))
        seen['grid']=time.monotonic()
    n.create_subscription(OccupancyGrid,C+'local_grid',grid,1)
    def check_health(now, *, startup=False):
        strict = startup or a.chair
        streams = [('wheel',.14),('decision',.16),('diag',2.),*((cam,.45) for cam in cameras)]
        if strict:
            streams.append(('grid',.65))
        for stream,limit in streams:
            if now-seen.get(stream,-math.inf)>limit:
                raise RuntimeError(f'{stream} missing or stale')
        if strict and (not lift.samples or not 0<=time.time()-lift.samples[-1][0]<.25):
            raise RuntimeError('metric lift feedback missing or stale')
        if ((strict and diag.get('lift_command_ready')!='true') or diag.get('level',2)>=2
                or d.get('clock_fault') or d.get('estop_latched')
                or (strict and (d.get('map_source')!='measured_metric'
                    or not 0<=time.time_ns()-maps['stamp_ns']<cfg['control']['map_ttl_s']*1e9
                    or not hw or not 0<=time.time_ns()-hw['stamp_ns']<250_000_000))):
            raise RuntimeError('bridge, lift, odometry, map or controller interlock')
        if bag.poll() is not None:
            if strict:raise RuntimeError('rosbag recorder exited')
            if 'recorder_exit' not in seen:
                seen['recorder_exit']=now
                log('recording_error',bag.returncode)
                print('rosbag recorder exited; events.jsonl recording continues.',flush=True)
        if now-seen.get('graph',-math.inf)>=.2:
            for topic,owner in (('/cmd_vel','alohamini_local_controller'),(C+'local_grid','rgb_grid_node'),
                                (C+'reference','lightnav_reference_node'),(C+'stop','lightnav_reference_node')):
                actual=[i.node_name for i in n.get_publishers_info_by_topic(topic)]
                expected=[] if topic=='/cmd_vel' and (a.dry_run or a.observe_only_graph) else [owner]
                if actual!=expected and (strict or topic=='/cmd_vel' or actual):
                    raise RuntimeError(f'unexpected publisher on {topic}')
            seen['graph']=now
    service=n.create_client(SetBool,'/alohamini_bridge/command_enable')
    def enable(on):
        req=SetBool.Request();req.data=on
        result=call(n,SetBool,'/alohamini_bridge/command_enable',req,1.2)
        log('bridge',[on, None if not result else result.success,None if not result else result.message])
        if not result or not result.success:raise RuntimeError('bridge enable/disable unacknowledged')
    def spin(dt):
        end=time.monotonic()+dt
        while time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.008)
    def trip(msg):
        estop.publish(Bool(data=True));log('estop',msg)
    bag=subprocess.Popen([sys.executable, str(Path(__file__).with_name("record.py")), str(a.out/"recording")],stdout=(a.out/'bag.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
    class EndObservation(Exception):
        """Operator interruption of a read-only dry run."""
    def interrupted(signum, frame):
        if a.dry_run:
            raise EndObservation(signum)
        raise InterruptedError(f'supervisor received signal {signum}')
    for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
    armed=False;result={'mode':'follow' if a.follow else 'chair' if a.chair else 'free'}
    try:
        spin(4.5)
        check_health(time.monotonic(), startup=True)
        control=cfg['control']
        if (diag.get('command_enabled')!='false' or not service.service_is_ready()
                or any(i.node_name=='alohamini_bridge' for i in n.get_subscriptions_info_by_topic('/cmd_vel'))):
            raise RuntimeError('native bridge must be connected and disabled at startup')
        if math.hypot(*wheel[:2])>control['still_linear_m_s'] or abs(wheel[2])>control['still_angular_rad_s']:
            raise RuntimeError('base must be stationary at startup')
        start_pose=Pose(hw['x'],hw['y'],hw['yaw'])
        epoch=hw['epoch']
        for k,data in images.items():(a.out/('start-'+k+'.jpg')).write_bytes(data)
        result.update(start_target=target.copy(),pose_start=[start_pose.x,start_pose.y,start_pose.yaw],last_state=d['state'],last_reason=d['reason'])
        passes = course is None or course.preflight(time.monotonic(),start_pose,maps,witnesses_by_stamp,epoch,
                          target,target_range(target,target_id,time.time_ns(),control['arrival_age_s']),d,vel[1],result)
        print(json.dumps(dict(preflight=passes,**result)),flush=True)
        result['preflight_passed']=passes
        if not a.operator_confirmed and not a.dry_run:
            if not passes:raise RuntimeError('static gate did not pass')
            return
        if not passes:raise RuntimeError('preflight: bridge stays disabled')
        start=time.monotonic()
        while True:
            now=time.monotonic()
            check_health(now)
            if hw['epoch']!=epoch:raise RuntimeError('odometry epoch changed')
            dist=target_range(target,target_id,time.time_ns(),control['arrival_age_s'])
            if dist is not None and dist<.105:
                raise RuntimeError('protective target range floor')
            if course:
                course.check(now-start,start_pose,Pose(hw["x"],hw["y"],hw["yaw"]),maps,history,epoch,target,
                             target_id,dist,witnesses_by_stamp,cfg,time.time_ns())
            done=completion(d,dist,wheel,control,a.chair,follow=a.follow)
            if done:
                result.update(outcome=done,arrival_at=target.copy(),elapsed_s=now-start,stop_source=d['stop_source']);break
            if a.dry_run and diag.get('command_enabled')!='false':
                raise RuntimeError('bridge enabled during dry-run')
            if not armed and not a.dry_run:
                armed=True;enable(True)
            spin(.012)
        if armed:enable(False)
        armed=False;spin(.7)
        result.update(final_pose=[hw['x'],hw['y'],hw['yaw']],final_wheel=wheel.copy(),final_decision=d['state'],final_target=target.copy())
        print(json.dumps(result),flush=True)
    except EndObservation as exc:
        signum=exc.args[0]
        result.update(outcome='observation_interrupted',signal=signum,last_target=target.copy())
        log('observation_interrupted',signum)
        print(f'Dry-run observation ended ({signal.Signals(signum).name}).',flush=True)
        raise SystemExit(128+signum) from None
    except BaseException as exc:
        log('failure',str(exc));result['failure']=str(exc)
        if armed:
            trip('abort')
        result.update(final_wheel_at_exception=wheel.copy(),last_decision=d.copy(),last_target=target.copy())
        raise
    finally:
        try:
            if armed:
                try:trip('disable')
                finally:enable(False)
                spin(.6)
            for k,data in images.items():(a.out/(k+'.jpg')).write_bytes(data)
            (a.out/'result.json').write_text(json.dumps(result,indent=2))
        finally:
            code = close(bag, process_group=True, timeout=30)
            f.close();n.destroy_node();rclpy.try_shutdown()
            if code: raise RuntimeError(f"ROS recording failed: {code}")
if __name__=='__main__':main()
