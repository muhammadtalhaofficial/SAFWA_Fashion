import { createRoot } from 'react-dom/client';
import App from './App.tsx';
import { RouterProvider } from './lib/router';
import { CartProvider } from './lib/cart';
import { WishlistProvider } from './lib/wishlist';
import { CustomerAuthProvider } from './lib/customerAuth';
import { AdminAuthProvider } from './admin/auth';
import './index.css';

createRoot(document.getElementById('root')!).render(
  <RouterProvider>
    <AdminAuthProvider>
      <CustomerAuthProvider>
        <WishlistProvider>
          <CartProvider>
            <App />
          </CartProvider>
        </WishlistProvider>
      </CustomerAuthProvider>
    </AdminAuthProvider>
  </RouterProvider>,
);
