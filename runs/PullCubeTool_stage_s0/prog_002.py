def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts_valid = None
    if pts is not None and len(pts) > 0:
        arr = np.asarray(pts, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            arr = arr[:, :3]
            finite = np.all(np.isfinite(arr), axis=1)
            arr = arr[finite]
            if len(arr) > 0:
                pts_valid = arr
    if pts_valid is None or len(pts_valid) == 0:
        res_tool = robot.find_color('red')
        if res_tool is not None:
            raw_xyz = np.array(res_tool[0], dtype=float)
            ctx['tool_xyz'] = np.array([raw_xyz[0] - 0.1205, raw_xyz[1] - 0.017, raw_xyz[2]], dtype=float)
            ctx['tool_yaw'] = 0.0
        else:
            ctx['tool_xyz'] = None
            ctx['tool_yaw'] = 0.0
    else:
        pts_c = pts_valid
        if len(pts_c) >= 20:
            xy = pts_c[:, :2]
            r_lo = np.percentile(xy, 1, axis=0) - 0.01
            r_hi = np.percentile(xy, 99, axis=0) + 0.01
            if r_hi[0] - r_lo[0] > 0.25 or r_hi[1] - r_lo[1] > 0.25:
                nx_c = min(60, max(1, int(math.ceil((r_hi[0] - r_lo[0]) / 0.05))))
                ny_c = min(60, max(1, int(math.ceil((r_hi[1] - r_lo[1]) / 0.05))))
                h2, ex, ey = np.histogram2d(xy[:, 0], xy[:, 1], bins=(nx_c, ny_c), range=[[float(r_lo[0]), float(r_hi[0])], [float(r_lo[1]), float(r_hi[1])]])
                pbi, pbj = np.unravel_index(int(np.argmax(h2)), h2.shape)
                cx0 = 0.5 * (float(ex[pbi]) + float(ex[pbi + 1]))
                cy0 = 0.5 * (float(ey[pbj]) + float(ey[pbj + 1]))
                keep = (np.abs(xy[:, 0] - cx0) < 0.24) & (np.abs(xy[:, 1] - cy0) < 0.24)
                if int(np.sum(keep)) >= 10:
                    pts_c = pts_c[keep]
        z = pts_c[:, 2]
        z_lo = float(np.percentile(z, 1))
        z_hi = float(np.percentile(z, 99))
        if z_hi - z_lo > 0.004 and len(pts_c) >= 20:
            nbins = max(3, min(120, int(math.ceil((z_hi - z_lo) / 0.002))))
            hist, edges = np.histogram(z, bins=nbins, range=(z_lo, z_hi))
            max_h = int(np.max(hist))
            thresh = max(3, int(0.15 * max_h))
            good_bins = np.where(hist >= thresh)[0]
            if len(good_bins) > 0:
                k = int(good_bins[-1])
                while k > 0 and hist[k - 1] >= hist[k]:
                    k -= 1
                z_peak = 0.5 * (float(edges[k]) + float(edges[k + 1]))
            else:
                z_peak = float(np.percentile(z, 95))
        else:
            z_peak = float(np.median(z))
        top_tight = pts_c[np.abs(pts_c[:, 2] - z_peak) <= 0.006]
        if len(top_tight) >= 10:
            z_top = float(np.median(top_tight[:, 2]))
            top_tight2 = pts_c[np.abs(pts_c[:, 2] - z_top) <= 0.004]
            if len(top_tight2) >= 10:
                z_top = float(np.median(top_tight2[:, 2]))
        else:
            z_top = float(np.percentile(pts_c[:, 2], 95))
        tool_z = z_top - 0.025
        top = pts_c[np.abs(pts_c[:, 2] - z_top) <= 0.008]
        if len(top) < 15:
            z_p98 = float(np.percentile(pts_c[:, 2], 98))
            top = pts_c[pts_c[:, 2] >= z_p98 - 0.015]
        if len(top) < 10:
            top = pts_c
        if len(top) >= 20:
            txy = top[:, :2]
            tr_lo = np.percentile(txy, 1, axis=0) - 0.01
            tr_hi = np.percentile(txy, 99, axis=0) + 0.01
            if tr_hi[0] - tr_lo[0] > 0.26 or tr_hi[1] - tr_lo[1] > 0.2:
                tnx = min(60, max(1, int(math.ceil((tr_hi[0] - tr_lo[0]) / 0.04))))
                tny = min(60, max(1, int(math.ceil((tr_hi[1] - tr_lo[1]) / 0.04))))
                th2, tex, tey = np.histogram2d(txy[:, 0], txy[:, 1], bins=(tnx, tny), range=[[float(tr_lo[0]), float(tr_hi[0])], [float(tr_lo[1]), float(tr_hi[1])]])
                tpbi, tpbj = np.unravel_index(int(np.argmax(th2)), th2.shape)
                tcx0 = 0.5 * (float(tex[tpbi]) + float(tex[tpbi + 1]))
                tcy0 = 0.5 * (float(tey[tpbj]) + float(tey[tpbj + 1]))
                tkeep = (np.abs(txy[:, 0] - tcx0) < 0.23) & (np.abs(txy[:, 1] - tcy0) < 0.2)
                if int(np.sum(tkeep)) >= 10:
                    top = top[tkeep]
        if len(top) < 5:
            mean_xy = np.mean(top[:, :2], axis=0)
            tool_x = float(mean_xy[0]) - 0.1205
            tool_y = float(mean_xy[1]) - 0.017
        else:
            x_min = float(np.percentile(top[:, 0], 0.5))
            x_max = float(np.percentile(top[:, 0], 99.5))
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            res = 0.0025 if len(top) >= 120 else 0.005
            pad = 0.04
            span_x = x_max - x_min + 2.0 * pad
            span_y = y_max - y_min + 2.0 * pad
            if span_x / res > 400 or span_y / res > 400:
                res = 0.005
            w1 = int(round(0.15 / res))
            w2 = int(round(0.05 / res))
            h_neg = int(round(0.025 / res))
            h_handle_pos = int(round(0.025 / res))
            h_hook_pos = int(round(0.1 / res))
            w_tot = w1 + w2
            h_tot = h_neg + h_hook_pos
            h_span = h_neg + h_handle_pos
            x0 = x_min - pad
            y0 = y_min - pad
            nx = int(math.ceil((x_max + pad - x0) / res)) + 1
            ny = int(math.ceil((y_max + pad - y0) / res)) + 1
            if nx < w_tot + 10:
                x0 -= 0.5 * (w_tot + 10 - nx) * res
                nx = w_tot + 10
            if ny < h_tot + 10:
                y0 -= 0.5 * (h_tot + 10 - ny) * res
                ny = h_tot + 10
            ix = np.floor((top[:, 0] - x0) / res).astype(int)
            iy = np.floor((top[:, 1] - y0) / res).astype(int)
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            cnt = np.zeros((nx, ny), dtype=np.int32)
            np.add.at(cnt, (ix[valid], iy[valid]), 1)
            sat = np.zeros((nx + 1, ny + 1), dtype=np.int32)
            sat[1:, 1:] = np.cumsum(np.cumsum(cnt, axis=0), axis=1)
            ni = nx - w_tot
            nj = ny - h_tot
            s1 = sat[w1:w1 + ni, h_span:h_span + nj] - sat[0:ni, h_span:h_span + nj] - sat[w1:w1 + ni, 0:nj] + sat[0:ni, 0:nj]
            s2 = sat[w_tot:w_tot + ni, h_tot:h_tot + nj] - sat[w1:w1 + ni, h_tot:h_tot + nj] - sat[w_tot:w_tot + ni, 0:nj] + sat[w1:w1 + ni, 0:nj]
            s_notch = sat[w1:w1 + ni, h_tot:h_tot + nj] - sat[0:ni, h_tot:h_tot + nj] - sat[w1:w1 + ni, h_span:h_span + nj] + sat[0:ni, h_span:h_span + nj]
            score = s1 + s2 - 2 * s_notch
            best_score = int(np.max(score))
            if best_score > 0:
                bi, bj = np.where(score == best_score)
                tool_x = x0 + float(np.mean(bi)) * res
                tool_y = y0 + (float(np.mean(bj)) + h_neg) * res
            else:
                tool_x = 0.5 * (x_min + (x_max - 0.2))
                handle_fallback = top[top[:, 0] < tool_x + 0.14]
                if len(handle_fallback) >= 10:
                    hy_min = float(np.percentile(handle_fallback[:, 1], 1.0))
                    hy_max = float(np.percentile(handle_fallback[:, 1], 99.0))
                    tool_y = 0.5 * (hy_min + hy_max)
                else:
                    tool_y = 0.5 * (y_min + 0.025 + (y_max - 0.1))
            if len(top) >= 30:
                tx_init = tool_x
                ty_init = tool_y
                tx_ests = []
                ty_ests = []
                h_strip = top[(top[:, 1] >= ty_init - 0.032) & (top[:, 1] <= ty_init + 0.018) & (top[:, 0] >= tx_init - 0.02) & (top[:, 0] <= tx_init + 0.22)]
                if len(h_strip) >= 15:
                    hx_lo = float(np.percentile(h_strip[:, 0], 0.5))
                    hx_hi = float(np.percentile(h_strip[:, 0], 99.5))
                    if 0.182 <= hx_hi - hx_lo <= 0.218:
                        cand = 0.5 * (hx_lo + (hx_hi - 0.2))
                        if abs(cand - tx_init) <= 0.012:
                            tx_ests.append(cand)
                k_strip = top[(top[:, 1] >= ty_init + 0.035) & (top[:, 1] <= ty_init + 0.112) & (top[:, 0] >= tx_init + 0.13) & (top[:, 0] <= tx_init + 0.22)]
                if len(k_strip) >= 12:
                    kx_lo = float(np.percentile(k_strip[:, 0], 1.0))
                    kx_hi = float(np.percentile(k_strip[:, 0], 99.0))
                    if 0.038 <= kx_hi - kx_lo <= 0.062:
                        cand = 0.5 * (kx_lo - 0.15 + (kx_hi - 0.2))
                        if abs(cand - tx_init) <= 0.012:
                            tx_ests.append(cand)
                s_strip = top[(top[:, 0] >= tx_init - 0.015) & (top[:, 0] <= tx_init + 0.14) & (top[:, 1] >= ty_init - 0.04) & (top[:, 1] <= ty_init + 0.04)]
                if len(s_strip) >= 15:
                    sy_lo = float(np.percentile(s_strip[:, 1], 0.5))
                    sy_hi = float(np.percentile(s_strip[:, 1], 99.5))
                    if 0.038 <= sy_hi - sy_lo <= 0.062:
                        cand = 0.5 * (sy_lo + sy_hi)
                        if abs(cand - ty_init) <= 0.012:
                            ty_ests.append(cand)
                kb_strip = top[(top[:, 0] >= tx_init + 0.158) & (top[:, 0] <= tx_init + 0.215) & (top[:, 1] >= ty_init - 0.04) & (top[:, 1] <= ty_init + 0.115)]
                if len(kb_strip) >= 15:
                    ky_lo = float(np.percentile(kb_strip[:, 1], 0.5))
                    ky_hi = float(np.percentile(kb_strip[:, 1], 99.5))
                    if 0.108 <= ky_hi - ky_lo <= 0.142:
                        cand = 0.5 * (ky_lo + 0.025 + (ky_hi - 0.1))
                        if abs(cand - ty_init) <= 0.012:
                            ty_ests.append(cand)
                if len(tx_ests) > 0:
                    tool_x = float(np.mean(tx_ests))
                if len(ty_ests) > 0:
                    tool_y = float(np.mean(ty_ests))
        ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
        ctx['tool_yaw'] = 0.0
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        ctx['cube_xyz'] = None
        ctx['cube_yaw'] = 0.0

def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = (float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2]))
    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.1
    robot.open()
    for dx in (0.03, 0.04, 0.05):
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)
    robot.close()
    robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0)
    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.2 - grasp_dx
    ctx['hook_dy'] = 0.058
    ctx['down_z'] = tz + 0.008

def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = (float(cube_xyz[0]), float(cube_xyz[1]))
    hook_dx_inner = ctx['hook_dx_inner']
    hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    hook_y = cy - hook_dy
    hook_x = None
    chosen_lift_z = lift_z
    for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
        cand_x = cx + 0.02 + margin - hook_dx_inner
        ok_lift = False
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, hook_y, lz], 0.0):
                chosen_lift_z = lz
                ok_lift = True
                break
        if ok_lift:
            if robot.move([cand_x, hook_y, down_z], 0.0):
                hook_x = cand_x
                break
            robot.move([cand_x, hook_y, chosen_lift_z], 0.0)
    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, down_z], 0.0)
    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['lift_z'] = chosen_lift_z

def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    hook_dy = ctx['hook_dy']
    for attempt in range(2):
        cube_y = hook_y + hook_dy
        desired_dist = 0.42
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.15
        target_cx = max(target_cx, -0.35)
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > hook_x:
            target_x = hook_x
        dist_x = hook_x - target_x
        steps = max(1, int(math.ceil(dist_x / 0.05)))
        curr_x = hook_x
        for i in range(1, steps + 1):
            nx = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx, hook_y, down_z], 0.0):
                curr_x = nx
        robot.move([curr_x, hook_y, lift_z], 0.0)
        robot.move([curr_x, hook_y - 0.1, lift_z], 0.0)
        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = (float(new_cube_xyz[0]), float(new_cube_xyz[1]))
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 1:
            break
        hook_y = ncy - hook_dy
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            if robot.move([cand_x, hook_y, lift_z], 0.0) and robot.move([cand_x, hook_y, down_z], 0.0):
                hook_x = cand_x
                break
        else:
            break