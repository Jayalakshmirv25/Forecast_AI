import React, { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

interface PlotlyChartProps {
  data: any[];
  layout?: Record<string, any>;
  height?: number;
  className?: string;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout = {},
  height = 360,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout = {
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#FAFBFD',
      colorway: ['#2563EB', '#0D9488', '#7C3AED', '#D97706', '#E11D48', '#0284C7'],
      font: {
        family: 'Inter, system-ui, sans-serif',
        color: '#475569',
        size: 11,
      },
      margin: { t: 36, r: 24, b: 44, l: 56 },
      xaxis: {
        gridcolor: '#EEF2F7',
        linecolor: '#CBD5E1',
        zerolinecolor: '#CBD5E1',
        tickfont: { color: '#64748B', size: 10 },
        showspikes: true,
        spikecolor: '#94A3B8',
        spikethickness: 1,
        spikedash: 'dot',
        ...(layout.xaxis || {}),
      },
      yaxis: {
        gridcolor: '#EEF2F7',
        linecolor: '#CBD5E1',
        zerolinecolor: '#CBD5E1',
        tickfont: { color: '#64748B', size: 10 },
        ...(layout.yaxis || {}),
      },
      legend: {
        orientation: 'h',
        yanchor: 'bottom',
        y: 1.03,
        xanchor: 'right',
        x: 1,
        bgcolor: 'rgba(255,255,255,0.9)',
        font: { size: 11, color: '#334155' },
        ...(layout.legend || {}),
      },
      hoverlabel: {
        bgcolor: '#0F172A',
        bordercolor: '#0F172A',
        font: { color: '#F8FAFC', size: 11.5, family: 'Inter, sans-serif' },
      },
      ...layout,
      height,
    };

    const config: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'] as any,
    };

    Plotly.react(el, data, mergedLayout, config);

    const observer = new ResizeObserver(() => {
      if (el) {
        Plotly.Plots.resize(el);
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  }, [data, layout, height]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el) {
        Plotly.purge(el);
      }
    };
  }, []);

  return <div ref={containerRef} className={`w-full ${className}`} style={{ minHeight: height }} />;
};
