package com.sf12.superresolution

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/** Isolated test-only A/B/C boundary experiment; production operators remain untouched. */
private fun boundaryClamp(v: Int, n: Int) = v.coerceIn(0, n - 1)
private fun boundaryDot(a: DoubleArray, b: DoubleArray): Double { var s=0.0; for(i in a.indices) s+=a[i]*b[i]; return s }

class BoundarySupportDiagnosticTest {
    private enum class Mode { A_ZERO, B_CLAMPED, C_INTERIOR }

    /** Edge extension E; adjoint scatter-adds all clamped taps, implementing E^T. */
    private class EdgeWarp(private val h: Int, private val w: Int,
        private val ys: DoubleArray, private val xs: DoubleArray) {
        private val n = h * w
        fun apply(input: DoubleArray): DoubleArray {
            require(input.size == n)
            val out = DoubleArray(n)
            for (p in 0 until n) {
                val y0=floor(ys[p]).toInt(); val x0=floor(xs[p]).toInt()
                val fy=ys[p]-y0; val fx=xs[p]-x0
                out[p] =
                    input[boundaryClamp(y0,h)*w+boundaryClamp(x0,w)]*(1-fy)*(1-fx) +
                    input[boundaryClamp(y0,h)*w+boundaryClamp(x0+1,w)]*(1-fy)*fx +
                    input[boundaryClamp(y0+1,h)*w+boundaryClamp(x0,w)]*fy*(1-fx) +
                    input[boundaryClamp(y0+1,h)*w+boundaryClamp(x0+1,w)]*fy*fx
            }
            return out
        }
        fun adjoint(values: DoubleArray): DoubleArray {
            require(values.size == n)
            val out=DoubleArray(n)
            for (p in 0 until n) {
                val y0=floor(ys[p]).toInt(); val x0=floor(xs[p]).toInt()
                val fy=ys[p]-y0; val fx=xs[p]-x0; val v=values[p]
                out[boundaryClamp(y0,h)*w+boundaryClamp(x0,w)] += v*(1-fy)*(1-fx)
                out[boundaryClamp(y0,h)*w+boundaryClamp(x0+1,w)] += v*(1-fy)*fx
                out[boundaryClamp(y0+1,h)*w+boundaryClamp(x0,w)] += v*fy*(1-fx)
                out[boundaryClamp(y0+1,h)*w+boundaryClamp(x0+1,w)] += v*fy*fx
            }
            return out
        }
    }

    private data class Frame(val zero: BilinearWarp2D?, val edge: EdgeWarp?,
        val down: AreaDownsample2D, val mask: DoubleArray) {
        fun apply(x: DoubleArray): DoubleArray {
            val z=edge?.apply(x) ?: requireNotNull(zero).apply(x)
            val y=down.apply(z)
            return DoubleArray(y.size) { y[it]*mask[it] }
        }
        fun adjoint(y: DoubleArray): DoubleArray {
            val masked=DoubleArray(y.size) { y[it]*mask[it] }
            val high=down.adjoint(masked)
            return edge?.adjoint(high) ?: requireNotNull(zero).adjoint(high)
        }
    }
    private class Model(val frames: List<Frame>, val obs: List<DoubleArray>) {
        val n=64
        fun predict(k:Int,x:DoubleArray)=frames[k].apply(x)
        fun normal(x:DoubleArray):DoubleArray {
            val out=DoubleArray(n)
            for (f in frames) { val y=f.apply(x); val z=f.adjoint(y); for(i in 0 until n) out[i]+=z[i] }
            return out
        }
        fun eval(x:DoubleArray):Pair<Double,DoubleArray> {
            var j=0.0; val g=DoubleArray(n)
            for(k in frames.indices) {
                val y=frames[k].apply(x)
                val r=DoubleArray(y.size) { y[it]-obs[k][it] }
                for(v in r) j+=0.5*v*v
                val z=frames[k].adjoint(r); for(i in 0 until n) g[i]+=z[i]
            }
            return j to g
        }
        fun parity(k:Int,x:DoubleArray,y:DoubleArray)=boundaryDot(frames[k].apply(x),y)-boundaryDot(x,frames[k].adjoint(y))
    }
    private fun field(dx:Float,dy:Float)=SrMotionField(
        sourceWidth=4,sourceHeight=4,previewWidth=4,previewHeight=4,
        originX=0f,originY=0f,spacingX=1f,spacingY=1f,columns=1,rows=1,
        dxPreview=floatArrayOf(dx),dyPreview=floatArrayOf(dy),confidenceValues=floatArrayOf(1f))
    private fun make(mode:Mode,obs:List<DoubleArray>):Model {
        val motions=listOf(field(0f,0f),field(.25f,-.125f),field(-.2f,.15f),
            field(.375f,.25f),field(-.3125f,-.1875f))
        val frames=motions.map { m ->
            val grid=SrMotionWarpGrid.fromMotionField(m,2)
            val mask=DoubleArray(16) { i ->
                if(mode==Mode.C_INTERIOR) {
                    val x=i%4; val y=i/4
                    if(x in 1..2 && y in 1..2) 1.0 else 0.0
                } else 1.0
            }
            val down=AreaDownsample2D(8,8,2)
            when(mode) {
                Mode.A_ZERO,Mode.C_INTERIOR -> Frame(grid.asBilinearWarp(),null,down,mask)
                Mode.B_CLAMPED -> Frame(null,EdgeWarp(8,8,grid.sourceY,grid.sourceX),down,mask)
            }
        }
        return Model(frames,obs.map{it.copyOf()})
    }

    private data class Spectrum(val values:DoubleArray,val vectors:Array<DoubleArray>)
    /** Jacobi diagonalisation of the symmetric 64x64 normal matrix. */
    private fun spectrum(m:Model):Spectrum {
        val n=m.n; val a=Array(n){DoubleArray(n)}; val v=Array(n){r->DoubleArray(n){c->if(r==c)1.0 else 0.0}}
        for(c in 0 until n) { val e=DoubleArray(n);e[c]=1.0;val col=m.normal(e);for(r in 0 until n)a[r][c]=col[r] }
        for(r in 0 until n) for(c in r+1 until n) {val z=(a[r][c]+a[c][r])*.5;a[r][c]=z;a[c][r]=z}
        for (sweep in 0 until 80) {
            var largest = 0.0
            var diagonalScale = 1.0
            for (i in 0 until n) {
                diagonalScale = maxOf(diagonalScale, abs(a[i][i]))
                for (j in i + 1 until n) largest = maxOf(largest, abs(a[i][j]))
            }
            if (largest < 2e-14 * diagonalScale) break
            val threshold = 2e-14 * diagonalScale
            for (p in 0 until n - 1) for (q in p + 1 until n) {
                val apq = a[p][q]
                if (abs(apq) <= threshold) continue
                val tau = (a[q][q] - a[p][p]) / (2.0 * apq)
                val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau))
                        else -1.0 / (-tau + sqrt(1.0 + tau * tau))
                val c = 1.0 / sqrt(1.0 + t * t)
                val s = t * c
                val app = a[p][p]; val aqq = a[q][q]
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0; a[q][p] = 0.0
                for (k in 0 until n) if (k != p && k != q) {
                    val akp = a[k][p]; val akq = a[k][q]
                    a[k][p] = c * akp - s * akq; a[p][k] = a[k][p]
                    a[k][q] = s * akp + c * akq; a[q][k] = a[k][q]
                }
                for (k in 0 until n) {
                    val vkp = v[k][p]; val vkq = v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
                }
            }
        }
        val order=(0 until n).sortedBy{a[it][it]}
        return Spectrum(DoubleArray(n){a[order[it]][order[it]]},Array(n){r->DoubleArray(n){c->v[r][order[c]]}})
    }
    private data class Cg(val objectives:List<Double>,val gradients:List<Double>,val x:DoubleArray)
    private fun cg(m:Model,start:DoubleArray,limit:Int):Cg {
        var x=start.copyOf();var (j,g)=m.eval(x);val objectives=mutableListOf(j)
        var r=DoubleArray(64){-g[it]};var p=r.copyOf();var rr=boundaryDot(r,r)
        val norms=mutableListOf(sqrt(rr))
        repeat(limit) {
            if(rr<1e-28)return@repeat
            val hp=m.normal(p);val curvature=boundaryDot(p,hp)
            if(!(curvature>0.0)||!curvature.isFinite())return@repeat
            val alpha=rr/curvature;if(!(alpha>0.0)||!alpha.isFinite())return@repeat
            for(i in 0 until 64)x[i]+=alpha*p[i]
            val nextEval=m.eval(x);j=nextEval.first;g=nextEval.second
            r=DoubleArray(64){-g[it]};val next=boundaryDot(r,r)
            objectives+=j;norms+=sqrt(next)
            if(!next.isFinite()||next<1e-28){rr=next;return@repeat}
            val beta=next/rr;for(i in 0 until 64)p[i]=r[i]+beta*p[i];rr=next
        }
        return Cg(objectives,norms,x)
    }
    private fun highFrequency(v:DoubleArray):Double {
        var hi=0.0;var all=0.0
        for(ky in 0 until 8)for(kx in 0 until 8){
            var re=0.0;var im=0.0
            for(y in 0 until 8)for(x in 0 until 8){
                val a=-2*Math.PI*(kx*x/8.0+ky*y/8.0);val z=v[y*8+x]
                re+=z*cos(a);im+=z*sin(a)
            }
            val power=re*re+im*im;all+=power
            val fx=minOf(kx,8-kx)/8.0;val fy=minOf(ky,8-ky)/8.0
            if(sqrt(fx*fx+fy*fy)>=.25)hi+=power
        }
        return hi/all
    }

    @Test fun `all three configurations preserve exact adjointness`() {
        val rng=Random(20261205);val x=DoubleArray(64){rng.nextDouble(-1.0,1.0)}
        val y=DoubleArray(16){rng.nextDouble(-1.0,1.0)}
        for(mode in Mode.values()){
            val m=make(mode,List(5){DoubleArray(16)})
            for(k in 0 until 5)assertTrue("$mode frame=$k parity=\${m.parity(k,x,y)}",abs(m.parity(k,x,y))<2e-12)
            val h1=m.normal(x);val h2=m.normal(x)
            for(i in 0 until 64)assertEquals("$mode repeat",h1[i],h2[i],0.0)
            assertTrue("$mode PSD",boundaryDot(x,h1)>=-1e-11)
        }
    }

    @Test fun `boundary spectrum weakest modes and CG trajectories are measured`() {
        val rng=Random(420512);val truth=DoubleArray(64){rng.nextDouble(-.8,.8)}
        val initial=DoubleArray(64){rng.nextDouble(-.2,.2)}
        val empty=List(5){DoubleArray(16)}
        // All configurations receive the same raw LR burst generated by the
        // zero-extension control. C applies M to both predictions and these
        // observations, so only the retained interior evidence enters its loss.
        val reference=make(Mode.A_ZERO,empty)
        val rawObservations=reference.frames.indices.map{k->reference.predict(k,truth)}
        for(mode in Mode.values()){
            val observations=if(mode==Mode.C_INTERIOR) rawObservations.map { frame ->
                DoubleArray(frame.size) { i ->
                    val x=i%4; val y=i/4
                    if(x in 1..2 && y in 1..2) frame[i] else 0.0
                }
            } else rawObservations
            val m=make(mode,observations);val e=spectrum(m)
            val max=e.values.last();val tolerance=max*1e-10
            val rank=e.values.count{it>tolerance}
            val minPositive=e.values.firstOrNull{it>tolerance}?:0.0
            val condition=if(rank<64||rank==0)Double.POSITIVE_INFINITY else max/minPositive
            val weak=DoubleArray(64){e.vectors[it][0]}
            var edge=0.0
            for(i in weak.indices){val x=i%8;val y=i/8;if(x<2||x>=6||y<2||y>=6)edge+=weak[i]*weak[i]}
            val a=cg(m,initial,40);val b=cg(m,initial,40)
            assertEquals("$mode deterministic objectives",a.objectives,b.objectives)
            assertEquals("$mode deterministic gradients",a.gradients,b.gradients)
            assertTrue("$mode finite solution",a.x.all{it.isFinite()})
            assertTrue("$mode objective descent",a.objectives.last()<a.objectives.first())
            assertTrue("$mode objective must not increase materially",a.objectives.zipWithNext().all { (u,v) ->
                v <= u + 128.0 * Math.ulp(maxOf(1.0, abs(u)))
            })
            println("BOUNDARY_DIAGNOSTIC mode=$mode lambda_min=\${e.values.first()} lambda_max=$max rank=$rank/64 rank_tolerance=$tolerance condition=$condition weakest_edge_energy=$edge weakest_high_frequency_energy=\${highFrequency(weak)} cg_iterations=\${a.objectives.size-1} objective_start=\${a.objectives.first()} objective_end=\${a.objectives.last()} gradient_start=\${a.gradients.first()} gradient_end=\${a.gradients.last()}")
            if(mode==Mode.C_INTERIOR)assertTrue("interior mask must expose rank loss",rank<64)
        }
    }
}
